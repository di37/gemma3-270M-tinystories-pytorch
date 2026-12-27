# Fixture chapter for tests/test_check_tutorial.py

A setup block whose variable the later blocks use:

```bash
GREETING=hello
SIZE=${SIZE:-small}
cd tests
```

A Python block is not run:

```python
raise SystemExit("python blocks are not run")
```

<!-- skip-check: needs a GPU -->
```bash
exit 3
```

A text block that quotes a fence line is not a bash block:

```text
```bash
not a command
```

  ```bash
  echo "$GREETING from $(basename "$PWD"), size $SIZE"
    echo "indented"
  ```
