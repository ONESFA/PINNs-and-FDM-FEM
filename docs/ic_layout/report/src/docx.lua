-- 연구보고서.docx 를 만들 때만 쓰는 pandoc 필터. 원고의 내용은 바꾸지 않고 표시 방법만 정한다.
-- 1. 식: Word 와 LibreOffice 에서 똑같이 보이도록 절댓값, 아래첨자 별표, 윗줄, 식 안의 빈칸을 적는 방법을 바꾼다.
-- 2. 표: 열의 너비를 내용에 맞춘다. 숫자로만 된 칸은 줄이 바뀌지 않게 한다.
local TEXT_WIDTH_IN = 6.30   -- A4, 좌우 여백 2.5 cm
local UNIT_IN = 0.070        -- 표 글자(9.5 pt) 한 칸의 너비. 한글은 두 칸
local PAD_IN = 0.17
local TOKEN_CAP = 28
local NBSP = "\u{00A0}"

local function fix_math(s)
  s = s:gsub("_{%*}", "_{\\text{\u{2217}}}")
  s = s:gsub("\\lvert", "\\left|"):gsub("\\rvert", "\\right|")
  s = s:gsub("\\bar{", "\\overline{")
  s = s:gsub("\\qquad", "\\text{\u{2003}\u{2003}}"):gsub("\\quad", "\\text{\u{2003}}")
  return s
end

function Math(el)
  el.text = fix_math(el.text)
  return el
end

local function dispwidth(s)
  local w = 0
  for _, cp in utf8.codes(s) do w = w + ((cp >= 0x1100 and cp ~= 0x2212) and 2 or 1) end
  return w
end

local function has_hangul(s)
  for _, cp in utf8.codes(s) do if cp >= 0xAC00 and cp <= 0xD7A3 then return true end end
  return false
end

local function mathwidth(s)   -- 식이 차지하는 칸 수의 어림. 명령어는 한 글자, 괄호와 첨자 기호는 0
  s = s:gsub("\\times", "xx"):gsub("\\mathrm", ""):gsub("\\text", ""):gsub("\\left", ""):gsub("\\right", "")
  s = s:gsub("\\hat", ""):gsub("\\tilde", ""):gsub("\\[,;!]", ""):gsub("\\%a+", "x"):gsub("[{}_^\\]", "")
  return utf8.len(s) or #s
end

-- 숫자, 부호, 괄호, 빗금으로만 된 칸이면 빈칸을 줄이 바뀌지 않는 빈칸으로 바꾼다
local function numeric(cell)
  local ok, any = true, false
  pandoc.walk_block(pandoc.Div(cell.contents), {
    Str = function(el)
      any = true
      if el.text:gsub("\u{2212}", "-"):find("[^%d%.,%-%+/%[%]%(%)%%]") then ok = false end
    end,
    Math = function() ok = false end, Code = function() ok = false end,
  })
  return ok and any
end

local function measure(cell)
  local w, tok, run = 0, 0, 0
  local function add(d) w = w + d; run = run + d; tok = math.max(tok, run) end
  pandoc.walk_block(pandoc.Div(cell.contents), {
    Str = function(el)
      if has_hangul(el.text) then run = 0 end
      add(dispwidth(el.text))
    end,
    Space = function() w = w + 1; run = 0 end,
    SoftBreak = function() w = w + 1; run = 0 end,
    Math = function(el) run = 0; add(mathwidth(el.text)); run = 0 end,
    Code = function(el) run = 0; add(math.ceil(#el.text * 0.92)); run = 0 end,   -- 표 안의 코드는 8.5 pt
  })
  return w, tok
end

local function each_cell(t, f)
  local function scan(rows)
    for _, row in ipairs(rows) do for i, cell in ipairs(row.cells) do f(i, cell) end end
  end
  scan(t.head.rows)
  for _, body in ipairs(t.bodies) do scan(body.body) end
end

function Table(t)
  local n = #t.colspecs
  local m, tok = {}, {}
  for i = 1, n do m[i] = 4; tok[i] = 0 end
  each_cell(t, function(i, cell)
    if numeric(cell) then
      cell.contents = pandoc.walk_block(pandoc.Div(cell.contents), { Space = function() return pandoc.Str(NBSP) end }).content
    end
    local w, k = measure(cell)
    if numeric(cell) then k = w end
    m[i] = math.max(m[i], w)
    tok[i] = math.max(tok[i], k)
  end)
  local need, needsum, f, total = {}, 0, {}, 0
  for i = 1, n do
    need[i] = (math.min(tok[i], TOKEN_CAP) * UNIT_IN + PAD_IN) / TEXT_WIDTH_IN
    needsum = needsum + need[i]
    f[i] = math.max(math.min(m[i], 130) ^ 0.75 - tok[i] ^ 0.75, 0)   -- 줄이 바뀌는 칸에 남는 너비를 나누어 준다
    total = total + f[i]
  end
  for i = 1, n do
    if needsum >= 1 then f[i] = need[i] / needsum
    elseif total > 0 then f[i] = need[i] + (1 - needsum) * f[i] / total
    else f[i] = need[i] / needsum end
    t.colspecs[i] = { t.colspecs[i][1], f[i] }
  end
  return t
end

return { { Math = Math }, { Table = Table } }
