import numpy as np

greekChars = [
   r"\pi", r"\alpha", r"\beta", r"\sigma", r"\Sigma",
   r"\gamma", r"\Gamma", r"\delta", r"\Delta", r"\zeta",
   r"\eta", r"\theta", r"\Theta", r"\epsilon", r"\varepsilon",
   r"\iota", r"\kappa", r"\varkappa", r"\lambda", r"\Lambda",
   r"\mu", r"\nu", r"\xi", r"\Xi", r"\Pi",
   r"\rho", r"\varrho", r"\tau", r"\phi", r"\Phi",
   r"\varphi", r"\chi", r"\psi", r"\Psi", r"\omega",
   r"\Omega", r"\vartheta", r"\varpi",
]

mathOperators = [
    r"\sum", r"\partial", r"\int", r"\cdot", "-", "+",
    r"\amalg", r"\cup", r"\oplus", r"\times", r"\ast",
    r"\triangleleft", r"\otimes", r"\triangleright", r"\diamond", r"\pm",
    r"\div", r"\bullet", r"\setminus", r"\uplus", r"\cap",
    r"\mp", r"\sqcap", r"\vee", r"\odot", r"\sqcup",
    r"\wedge", r"\circ", r"\ominus", r"\star", r"\wr",
    r"\barwedge", r"\circledcirc", r"\boxdot", r"\ltimes", r"\boxplus",
    r"\boxtimes", r"\rtimes", r"\circledast", r"\lhd", r"\prod",
    r"\coprod", r"\oint", r"\parr", r"\with", r"\fint",
    r"\varoiint", r"\oiint", r"\nabla", r"\neg", r"\sqrt{}",
]

mathUnicodeMap = {
    r"\sum":             "2211",  # ∑
    r"\partial":         "2202",  # ∂
    r"\int":             "222B",  # ∫
    r"\cdot":            "22C5",  # ⋅
    "-":                 "002D",  # -
    "+":                 "002B",  # +
    r"\amalg":           "2A3F",  # ⨿
    r"\cup":             "222A",  # ∪
    r"\oplus":           "2295",  # ⊕
    r"\times":           "00D7",  # ×
    r"\ast":             "2217",  # ∗
    r"\triangleleft":    "25C1",  # ◁
    r"\otimes":          "2297",  # ⊗
    r"\triangleright":   "25B7",  # ▷
    r"\diamond":         "22C4",  # ⋄
    r"\pm":              "00B1",  # ±
    r"\div":             "00F7",  # ÷
    r"\bullet":          "2219",  # ∙
    r"\setminus":        "2216",  # ∖
    r"\uplus":           "228E",  # ⊎
    r"\cap":             "2229",  # ∩
    r"\mp":              "2213",  # ∓
    r"\sqcap":           "2293",  # ⊓
    r"\vee":             "2228",  # ∨
    r"\odot":            "2299",  # ⊙
    r"\sqcup":           "2294",  # ⊔
    r"\wedge":           "2227",  # ∧
    r"\circ":            "2218",  # ∘
    r"\ominus":          "2296",  # ⊖
    r"\star":            "22C6",  # ⋆
    r"\wr":              "2240",  # ≀
    r"\barwedge":        "22BC",  # ⊼
    r"\circledcirc":     "229A",  # ⊚
    r"\boxdot":          "22A1",  # ⊡
    r"\ltimes":          "22C9",  # ⋉
    r"\boxplus":         "229E",  # ⊞
    r"\boxtimes":        "22A0",  # ⊠
    r"\rtimes":          "22CA",  # ⋊
    r"\circledast":      "229B",  # ⊛
    r"\lhd":             "22B2",  # ⊲
    r"\prod":            "220F",  # ∏
    r"\coprod":          "2210",  # ∐
    r"\oint":            "222E",  # ∮
    r"\parr":            "214B",  # ⅋
    r"\with":            "0026",  # &
    r"\fint":            "2A0F",  # ⨏
    r"\varoiint":        "222F",  # ∯
    r"\oiint":           "222F",  # ∯
    r"\nabla":           "2207",  # ∇
    r"\neg":             "00AC",  # ¬
    r"\sqrt{}":          "221A",  # √
}

greekUnicodeMap = {
    r"\alpha":      "03B1",  # α
    r"\beta":       "03B2",  # β
    r"\gamma":      "03B3",  # γ
    r"\Gamma":      "0393",  # Γ
    r"\delta":      "03B4",  # δ
    r"\Delta":      "0394",  # Δ
    r"\epsilon":    "03F5",  # ϵ
    r"\varepsilon": "03B5",  # ε
    r"\zeta":       "03B6",  # ζ
    r"\eta":        "03B7",  # η
    r"\theta":      "03B8",  # θ
    r"\vartheta":   "03D1",  # ϑ
    r"\Theta":      "0398",  # Θ
    r"\iota":       "03B9",  # ι
    r"\kappa":      "03BA",  # κ
    r"\varkappa":   "03F0",  # ϰ
    r"\lambda":     "03BB",  # λ
    r"\Lambda":     "039B",  # Λ
    r"\mu":         "03BC",  # μ
    r"\nu":         "03BD",  # ν
    r"\xi":         "03BE",  # ξ
    r"\Xi":         "039E",  # Ξ
    r"\pi":         "03C0",  # π
    r"\varpi":      "03D6",  # ϖ
    r"\Pi":         "03A0",  # Π
    r"\rho":        "03C1",  # ρ
    r"\varrho":     "03F1",  # ϱ
    r"\sigma":      "03C3",  # σ
    r"\Sigma":      "03A3",  # Σ
    r"\tau":        "03C4",  # τ
    r"\phi":        "03D5",  # ϕ
    r"\varphi":     "03C6",  # φ
    r"\Phi":        "03A6",  # Φ
    r"\chi":        "03C7",  # χ
    r"\psi":        "03C8",  # ψ
    r"\Psi":        "03A8",  # Ψ
    r"\omega":      "03C9",  # ω
    r"\Omega":      "03A9",  # Ω
}


class CharMap:
    '''
    Manages character categories, and converts between LaTeX symbols and numerical labels for model training and prediction.
    '''
    def __init__(self, category : str):
        '''
        Initializes a CharMap object for a given character category.
        category: str, either "math" or "greek"
        '''
        self.category = category
        self.unicodeMap = {}
        if category == "math":
            self.symbols = mathOperators
            self.unicodeMap = mathUnicodeMap
        elif category == "greek":
            self.symbols = greekChars
            self.unicodeMap = greekUnicodeMap
        else:
            raise ValueError("Invalid category")

    # Getters, no setters (fixed char sets)
    def getNumClasses(self) -> int:
        return len(self.symbols)

    def getIndex(self, symbol : str) -> int:
        return self.symbols.index(symbol)

    def getSymbol(self, index : int) -> str:
        return self.symbols[index]

    def getUnicodeHex(self, symbol):
        return self.unicodeMap[symbol]

    def getUnicode(self, symbol):
        code = int(self.getUnicodeHex(symbol), 16)
        return chr(code)

    def oneHotEncoding(self, symbol : str) -> np.ndarray:
        '''
        Converts a LaTeX symbol to a one-hot encoded array.
        '''
        ohe = np.zeros(self.getNumClasses())
        ohe[self.getIndex(symbol)] = 1
        return ohe
