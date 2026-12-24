-- Let inline code continue on the next line after a separator, so that long names stay
-- inside the margins and the table columns.

local ESCAPES = {
  ["\\"] = "\\textbackslash{}", ["~"] = "\\textasciitilde{}", ["^"] = "\\textasciicircum{}",
  ["{"] = "\\{", ["}"] = "\\}", ["#"] = "\\#", ["$"] = "\\$", ["%"] = "\\%", ["&"] = "\\&",
  ["_"] = "\\_", ["-"] = "\\mbox{-}", ["'"] = "\\textquotesingle{}", ['"'] = '\\textquotedbl{}',
}
local SEPARATORS = "[_./,=(%[]"

function Code(element)
  local text = element.text:gsub(".", function(character)
    local latex = ESCAPES[character] or character
    return character:match(SEPARATORS) and latex .. "\\allowbreak{}" or latex
  end):gsub("%(\\allowbreak{}%)", "()")
  return pandoc.RawInline("latex", "\\texttt{" .. text .. "}")
end
