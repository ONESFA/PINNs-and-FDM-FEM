-- Give every table explicit column widths.
-- 1. Each column starts with a weight that grows with its widest cell (measure^0.6),
--    so a long text column does not squeeze a short label column.
-- 2. No column is made narrower than its longest unbreakable piece (a word, a formula,
--    a code span), so short labels such as "계산량" stay on one line.
-- Hangul and other wide characters count double; TeX math counts about half its source length.
local TEXT_WIDTH_IN = 6.2   -- usable text width of the reference document (A4)
local UNIT_IN = 0.085       -- width of one narrow character at body size
local PAD_IN = 0.16         -- left + right cell padding
local TOKEN_CAP = 24        -- longest piece that is allowed to force a width

local function dispwidth(s)
  local w = 0
  for _, cp in utf8.codes(s) do
    w = w + ((cp >= 0x1100) and 2 or 1)
  end
  return w
end

local function measure(cell)
  local w, tok = 0, 0
  pandoc.walk_block(pandoc.Div(cell.contents), {
    Str = function(el) local d = dispwidth(el.text); w = w + d; tok = math.max(tok, d) end,
    Space = function() w = w + 1 end,
    Math = function(el) local d = math.ceil(#el.text * 0.45); w = w + d; tok = math.max(tok, d) end,
    Code = function(el) w = w + #el.text; tok = math.max(tok, #el.text) end,
  })
  return w, tok
end

function Table(t)
  local n = #t.colspecs
  local m, tok = {}, {}
  for i = 1, n do m[i] = 8; tok[i] = 0 end
  local function scan(rows)
    for _, row in ipairs(rows) do
      for i, cell in ipairs(row.cells) do
        if i <= n then
          local w, k = measure(cell)
          m[i] = math.max(m[i], w)
          tok[i] = math.max(tok[i], k)
        end
      end
    end
  end
  scan(t.head.rows)
  for _, body in ipairs(t.bodies) do scan(body.body) end

  local f, total = {}, 0
  for i = 1, n do
    f[i] = math.min(m[i], 120) ^ 0.6
    total = total + f[i]
  end
  for i = 1, n do f[i] = f[i] / total end

  local need, needsum = {}, 0
  for i = 1, n do
    need[i] = (math.min(tok[i], TOKEN_CAP) * UNIT_IN + PAD_IN) / TEXT_WIDTH_IN
    needsum = needsum + need[i]
  end
  if needsum >= 1 then
    for i = 1, n do f[i] = need[i] / needsum end
  else
    local fixed = {}
    for _ = 1, n do
      local changed, fixedsum, freesum = false, 0, 0
      for i = 1, n do
        if not fixed[i] and f[i] < need[i] then fixed[i] = true; changed = true end
      end
      for i = 1, n do
        if fixed[i] then f[i] = need[i]; fixedsum = fixedsum + need[i] else freesum = freesum + f[i] end
      end
      for i = 1, n do
        if not fixed[i] and freesum > 0 then f[i] = f[i] * (1 - fixedsum) / freesum end
      end
      if not changed then break end
    end
  end

  for i = 1, n do t.colspecs[i] = {t.colspecs[i][1], f[i]} end
  return t
end
