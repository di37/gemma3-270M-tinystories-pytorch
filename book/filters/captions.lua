--[[
Captions for tables and diagrams (used by tutorial.lua).

Markdown convention: a paragraph directly above a table or a ```mermaid
block that starts with **Table:** or **Figure:** is that item's caption:

    **Table:** Size presets and their run times

    | Preset | ... |

The paragraph is removed and the item becomes a numbered figure: "Table 4.2"
(caption above) or "Figure 6.1" (caption below), labelled <tab-04-02> or
<fig-06-01>, and listed in the List of Tables / List of Figures. Numbers
count per chapter in reading order; the chapter number is the NN of the
chapter's file name.

A table or Mermaid block without a caption is an error unless the build runs
with --allow-uncaptioned, which turns each one into a warning.
]]

local M = {}

local KINDS = { ["Table:"] = "table", ["Figure:"] = "figure" }
local PREVIEW_CHARS = 90

local function typst_string(s)
  return '"' .. s:gsub("\\", "\\\\"):gsub('"', '\\"') .. '"'
end

local function to_typst(inlines)
  local text = pandoc.write(pandoc.Pandoc({ pandoc.Plain(inlines) }), "typst")
  return (text:gsub("%s+$", ""))
end

-- The caption kind and text of a "**Table:** ..." paragraph, or nil.
local function caption_of(block)
  if block == nil or block.t ~= "Para" or #block.content == 0 then return nil end
  local first = block.content[1]
  if first.t ~= "Strong" then return nil end
  local kind = KINDS[pandoc.utils.stringify(first.content)]
  if kind == nil then return nil end
  local rest = pandoc.List()
  for i = 2, #block.content do rest:insert(block.content[i]) end
  while #rest > 0 and (rest[1].t == "Space" or rest[1].t == "SoftBreak") do rest:remove(1) end
  return kind, rest
end

local function is_mermaid(block)
  return block.t == "CodeBlock" and block.classes:includes("mermaid")
end

local function item_kind(block)
  if block.t == "Table" then return "table" end
  if is_mermaid(block) then return "figure" end
  return nil
end

-- The first lines of an item, to name it in messages.
local function preview(block)
  if block.t == "Table" then
    local cells = pandoc.List()
    for _, cell in ipairs(block.head.rows[1] and block.head.rows[1].cells or {}) do
      cells:insert(pandoc.utils.stringify(cell.contents))
    end
    return "table | " .. table.concat(cells, " | ") .. " |"
  end
  local lines = pandoc.List()
  for line in (block.text .. "\n"):gmatch("(.-)\n") do
    if #lines < 2 then lines:insert((line:gsub("^%s+", ""))) end
  end
  local text = "```mermaid " .. table.concat(lines, " / ")
  return #text > PREVIEW_CHARS and (text:sub(1, PREVIEW_CHARS) .. " ...") or text
end

--- Create the caption handler for one chapter.
-- @param chapter string two-digit chapter number, e.g. "04"
-- @param allow_uncaptioned boolean warn instead of failing
-- @param diagram function(CodeBlock) -> Typst expression for the drawing
-- @return table with a topdown Blocks filter and a finish() check
function M.new(chapter, allow_uncaptioned, diagram)
  local counts = { table = 0, figure = 0 }
  local problems = pandoc.List()
  local number_prefix = tostring(tonumber(chapter))

  local function numbered(kind, inlines, body)
    counts[kind] = counts[kind] + 1
    local n = counts[kind]
    local label = string.format("%s-%s-%02d", kind == "table" and "tab" or "fig", chapter, n)
    return pandoc.RawBlock("typst", string.format(
      "#numbered-figure(kind: %s, number: %s, label-name: %s, caption: [%s], %s)",
      kind == "table" and "table" or "image", typst_string(number_prefix .. "." .. n),
      typst_string(label), to_typst(inlines), body))
  end

  local function table_body(t)
    return "[\n" .. pandoc.write(pandoc.Pandoc({ t }), "typst") .. "]"
  end

  local function report(block, why)
    problems:insert("  " .. preview(block) .. (why and ("  (" .. why .. ")") or ""))
  end

  local function blocks(list)
    local out = pandoc.Blocks({})
    local mislabelled = false  -- the item below a wrong-kind caption, already reported
    local i = 1
    while i <= #list do
      local block, next_block = list[i], list[i + 1]
      local kind, text = caption_of(block)
      local next_kind = next_block and item_kind(next_block)
      if kind and next_kind == kind then
        local body = kind == "table" and table_body(next_block) or diagram(next_block)
        out:insert(numbered(kind, text, body))
        i = i + 2
      else
        local own = item_kind(block)
        if own and not mislabelled then report(block) end
        mislabelled = kind ~= nil and next_kind ~= nil
        if mislabelled then report(next_block, "its caption says " .. kind) end
        if is_mermaid(block) then
          out:insert(pandoc.RawBlock("typst", "#book-figure(" .. diagram(block) .. ")"))
        else
          out:insert(block)
        end
        i = i + 1
      end
    end
    return out
  end

  local function finish()
    if #problems == 0 then return end
    local head = string.format("Chapter %s: %d table(s)/diagram(s) without a caption paragraph "
      .. "('**Table:** ...' or '**Figure:** ...' directly above):\n", chapter, #problems)
    local message = head .. table.concat(problems, "\n")
    if allow_uncaptioned then
      io.stderr:write("[warning] " .. message .. "\n")
    else
      error(message .. "\nAdd the captions, or build with --allow-uncaptioned.", 0)
    end
  end

  return { filter = { Blocks = blocks, traverse = "topdown" }, finish = finish }
end

return M
