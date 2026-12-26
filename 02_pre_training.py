## Loading Training configuration
from training import learning_rate, max_iters, warmup_steps, min_lr, eval_iters, batch_size, block_size, gradient_accumulation_steps, device, device_type, dtype, ctx, param_dtype, logger_backend
from training import build_lr_scheduler, RunLogger
from training import save_training_state, load_training_state, TRAINING_STATE_PATH
import os
import torch

## Model architecture
from architecture import model_config, Gemma3Model

# Observe progress
from tqdm.auto import tqdm

## Data Loading
from training import get_batch, estimate_loss


model_config["dtype"] = param_dtype  # FIX: float32 master weights; ctx autocasts matmuls to bfloat16

torch.manual_seed(123)
model = Gemma3Model(model_config)

# For reproducibility 
torch.set_default_device(device)
torch.manual_seed(42)


##PUT IN WEIGHT DECAY, CHANGED BETA2 to 0.95
optimizer =  torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.1, eps=1e-9) #weight decay for regularization

# FIX: linear warmup then cosine decay to min_lr, stepped once per optimizer update (see training/lr_schedule.py)
scheduler, total_updates = build_lr_scheduler(optimizer, learning_rate, min_lr, warmup_steps, max_iters, gradient_accumulation_steps)

# https://stackoverflow.com/questions/72534859/is-gradscaler-necessary-with-mixed-precision-training-with-pytorch
scaler = torch.amp.GradScaler('cuda', enabled=(dtype == 'float16'))  # FIX: torch.cuda.amp.GradScaler is deprecated


# ### Pre-training the SLM 


training_config_selected_for_logs = {
    "learning_rate": learning_rate, 
    "max_iters": max_iters, #increase from 25000
    "warmup_steps": warmup_steps, #smoother initial train, earlier 100
    "min_lr": min_lr, #lower rate, earlier 5e-4
    "eval_iters": eval_iters, # increased from 100
    "batch_size": batch_size, # changed from 16, better gradient estimate
    "block_size": block_size, #changed from 64, capture longer range dependencies
}


best_val_loss = float('inf')
best_model_params_path = "data/models/best_model_params.pt"
train_loss_list, validation_loss_list = [], []
start_iter = 0                 # ADDED (resume): first micro-batch of this session
save_pending = False           # ADDED (resume): save full state after the next optimizer update


# FIX: W&B is optional; without a W&B login the run logs to data/models/train_log.jsonl
with RunLogger(backend=logger_backend, project="pretraining-gemma3_270b", config=training_config_selected_for_logs,
               resume=os.path.exists(TRAINING_STATE_PATH)) as run:
    # Ensure model is on the correct device
    model = model.to(device)

    # ADDED (resume): continue from data/models/training_state.pt if a previous run saved one
    state = load_training_state(TRAINING_STATE_PATH, model, optimizer, scheduler, scaler)
    if state is not None:
        start_iter = state["epoch"] + 1
        best_val_loss = state["best_val_loss"]
        train_loss_list, validation_loss_list = state["train_loss_list"], state["validation_loss_list"]
        print(f"[resume] continuing at micro-batch {start_iter} (best val loss {best_val_loss:.4f})")

    # Magic
    run.watch(model, log_freq=100)

    # In your training loop
    for epoch in tqdm(range(start_iter, max_iters), initial=start_iter, total=max_iters):
        if epoch % eval_iters == 0 and epoch != 0:
            # Ensure estimate_loss uses the correct device
            losses = estimate_loss(model, eval_iters, ctx, block_size, batch_size, device, device_type)
            train_loss = losses['train']
            val_loss = losses['val']
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            print(f"The current learning rate: {optimizer.param_groups[0]['lr']:.5f}")
            train_loss_list += [losses['train']]
            validation_loss_list += [losses['val']]

            run.log({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": current_lr,
                "best_val_loss": best_val_loss
            }, step=epoch)

            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                torch.save(model.state_dict(), best_model_params_path)
                run.log({"best_model_saved_at_epoch": epoch, "best_val_loss": best_val_loss}, step=epoch)
            save_pending = True

        # Ensure X and y are on the correct device
        X, y = get_batch("train", block_size, batch_size, device, device_type)
        X, y = X.to(device), y.to(device)

        with ctx:
            logits, loss = model(X, y)
            loss = loss / gradient_accumulation_steps
            scaler.scale(loss).backward()
            run.log({"batch_loss": loss.item()}, step=epoch)

        if ((epoch + 1) % gradient_accumulation_steps == 0) or (epoch + 1 == max_iters):
            scaler.unscale_(optimizer)  # FIX: clip the real gradients, not fp16-scaled ones (no-op for bf16)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            run.log({"grad_norm": grad_norm}, step=epoch)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()  # FIX: once per optimizer update, not per micro-batch
            if save_pending:  # ADDED (resume): gradients are zero here, so the saved state is exact
                save_training_state(TRAINING_STATE_PATH, model, optimizer, scheduler, scaler, epoch,
                                    best_val_loss, train_loss_list, validation_loss_list)
                save_pending = False

    # ADDED (resume): mark the run as finished, so running the script again does not re-train the tail
    if start_iter < max_iters:
        save_training_state(TRAINING_STATE_PATH, model, optimizer, scheduler, scaler, max_iters - 1,
                            best_val_loss, train_loss_list, validation_loss_list)
    else:
        print(f"[resume] the run already finished all {max_iters} micro-batches; delete {TRAINING_STATE_PATH} to start over")

