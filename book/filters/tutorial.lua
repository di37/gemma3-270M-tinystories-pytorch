--[[
Pandoc Lua filter: shape one tutorial chapter (GFM) into Typst for the book.

Metadata (passed by book/builder/chapters.py with -M):
  chapter            two-digit chapter number, e.g. "03"
  chapters           the NN of every chapter in the book, e.g. "00,01,02"
  book-dir           filesystem path of book/ (the Typst --root)
  allow-uncaptioned  "true" to warn about uncaptioned items instead of failing

What it does:
  * "# Chapter N — Title" gets the label <ch-NN>; deeper headings get
    <ch-NN-slug> so labels stay unique across chapters.
  * Links: "NN-name.md[#anchor]" -> internal link to <ch-NN[-anchor]>;
    "../path[#L1-L9]" -> the file on GitHub; absolute URLs are kept.
  * ```mermaid blocks -> the Fletcher drawing book/diagrams/mermaid-<hash>.typ
    if it exists, else the exported SVG book/figures/mermaid-<hash>.svg,
    else the build fails (a changed diagram must not show a stale picture).
  * "**Table:** ..." / "**Figure:** ..." paragraphs directly above a table or
    a mermaid block become numbered captions (see captions.lua); a missing
    caption fails the build unless allow-uncaptioned is "true".
  * The first block quote of the chapter -> #book-insight[...] (the brand insight box).
  * <details><summary>T</summary> ... </details> -> #answer(title: "T")[...].
  * Inline HTML that is not markup (e.g. "<eot>" in prose) is kept as text;
    <br> becomes a line break.
  * Table columns are left to Typst (auto widths) instead of equal splits.
]]

local GITHUB = "https://github.com/di37/gemma3-270M-tinystories-pytorch/blob/main/"
local HASH_LENGTH = 12
local MM_PER_PX = 25.4 / 96
local MAX_WIDTH_MM = 160   -- A4 text width with the theme's 2.5 cm margins
local MAX_HEIGHT_MM = 200  -- leaves room for a heading and a line of text

local chapter = "00"
local book_dir = "book"
local allow_uncaptioned = false
local book_chapters = {}  -- the NN of every chapter in the book

package.path = PANDOC_SCRIPT_FILE:match("^(.*[/\\])") .. "?.lua;" .. package.path
local captions = require("captions")
local caption_pass = nil

local function trim(s)
  return (s:gsub("^%s+", ""):gsub("%s+$", ""))
end

local function file_exists(path)
  local handle = io.open(path, "r")
  if handle == nil then return false end
  handle:close()
  return true
end

local function read_file(path)
  local handle = assert(io.open(path, "r"))
  local text = handle:read("a")
  handle:close()
  return text
end

local function typst_string(s)
  return '"' .. s:gsub("\\", "\\\\"):gsub('"', '\\"') .. '"'
end

local function raw(text)
  return pandoc.RawBlock("typst", text)
end

-- Metadata --------------------------------------------------------------

local function read_meta(meta)
  if meta.chapter then chapter = pandoc.utils.stringify(meta.chapter) end
  allow_uncaptioned = meta["allow-uncaptioned"] ~= nil
    and pandoc.utils.stringify(meta["allow-uncaptioned"]) == "true"
  if meta["book-dir"] then book_dir = pandoc.utils.stringify(meta["book-dir"]) end
  if meta.chapters then
    for num in pandoc.utils.stringify(meta.chapters):gmatch("%d%d") do book_chapters[num] = true end
  end
end

-- Headings and links ----------------------------------------------------

local function header(h)
  local label = "ch-" .. chapter
  if h.level > 1 then label = label .. "-" .. h.identifier end
  return pandoc.Header(h.level, h.content, pandoc.Attr(label, h.classes, h.attributes))
end

local function retarget(target)
  if target:match("^%a[%w+.-]*:") then return target end            -- absolute URL
  if target:match("^#") then return "#ch-" .. chapter .. "-" .. target:sub(2) end
  local num, anchor = target:match("^%.?/?(%d%d)%-[^/#]+%.md(.*)$")
  if num and not book_chapters[num] then
    io.stderr:write("[warning] chapter " .. chapter .. ": link to " .. target
      .. ", which is not a chapter of the book; linking to GitHub instead\n")
    return GITHUB .. "tutorial/" .. target:gsub("^%./", "")
  end
  if num then
    if anchor ~= "" and anchor ~= "#" then return "#ch-" .. num .. "-" .. anchor:sub(2) end
    return "#ch-" .. num
  end
  local repo_path = target:match("^%.%./(.*)$")
  if repo_path then return GITHUB .. repo_path end
  return GITHUB .. "tutorial/" .. target:gsub("^%./", "")
end

local function link(l)
  return pandoc.Link(l.content, retarget(l.target), l.title, l.attr)
end

-- Diagrams ---------------------------------------------------------------

local function svg_width_mm(svg_path)
  local w, h = read_file(svg_path):match('viewBox="[%d.%-]+ [%d.%-]+ ([%d.]+) ([%d.]+)"')
  if w == nil then return MAX_WIDTH_MM end
  local width, height = tonumber(w) * MM_PER_PX, tonumber(h) * MM_PER_PX
  local scale = math.min(1, MAX_WIDTH_MM / width, MAX_HEIGHT_MM / height)
  return width * scale
end

-- The Typst expression that draws a Mermaid block: its Fletcher file, else
-- its exported SVG; neither is an error.
local function diagram(code)
  local name = "mermaid-" .. pandoc.utils.sha1(trim(code.text)):sub(1, HASH_LENGTH)
  if file_exists(book_dir .. "/diagrams/" .. name .. ".typ") then
    return "include " .. typst_string("/diagrams/" .. name .. ".typ")
  end
  local svg = book_dir .. "/figures/" .. name .. ".svg"
  if file_exists(svg) then
    return string.format("image(%s, width: %.1fmm)",
      typst_string("/figures/" .. name .. ".svg"), svg_width_mm(svg))
  end
  error("Chapter " .. chapter .. ": no diagram for this Mermaid block. Expected book/diagrams/"
    .. name .. ".typ (Fletcher) or book/figures/" .. name .. ".svg (exported). "
    .. "See book/README.md, 'Diagrams'.")
end

-- Inline HTML, tables --------------------------------------------------------

local function raw_inline(r)
  if r.format ~= "html" then return nil end
  if r.text:match("^<br%s*/?>$") then return pandoc.LineBreak() end
  return pandoc.Str(r.text)
end

local function table_(t)
  local specs = pandoc.List()
  for _, spec in ipairs(t.colspecs) do specs:insert({ spec[1], pandoc.ColWidthDefault }) end
  return pandoc.Table(t.caption, specs, t.head, t.bodies, t.foot, t.attr)
end

-- Block structure: first quote, answers --------------------------------------

local function html_block(block, pattern)
  return block.t == "RawBlock" and block.format == "html" and block.text:match(pattern)
end

local function restructure(doc)
  local out = pandoc.Blocks({})
  local quoted, open_answers = false, 0
  for _, block in ipairs(doc.blocks) do
    if html_block(block, "^%s*<details") then
      local title = block.text:match("<summary>(.-)</summary>") or "Answer"
      out:insert(raw("#answer(title: " .. typst_string(trim(title)) .. ")["))
      open_answers = open_answers + 1
    elseif html_block(block, "^%s*</details>%s*$") then
      out:insert(raw("]"))
      open_answers = open_answers - 1
    elseif block.t == "BlockQuote" and not quoted then
      quoted = true
      out:insert(raw("#book-insight["))
      out:extend(block.content)
      out:insert(raw("]"))
    elseif block.t == "RawBlock" and block.format == "html" then
      io.stderr:write("[tutorial.lua] chapter " .. chapter .. ": dropped HTML block: " .. block.text .. "\n")
    else
      out:insert(block)
    end
  end
  if open_answers ~= 0 then error("Chapter " .. chapter .. ": unbalanced <details> blocks") end
  return pandoc.Pandoc(out, doc.meta)
end

local function caption_items(doc)
  caption_pass = captions.new(chapter, allow_uncaptioned, diagram)
  return doc:walk(caption_pass.filter)
end

local function finish(doc)
  caption_pass.finish()
  return restructure(doc)
end

return {
  { Meta = read_meta },
  { Header = header, Link = link, RawInline = raw_inline, Table = table_ },
  { Pandoc = caption_items },
  { Pandoc = finish },
}
