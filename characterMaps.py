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


class CharMap:
    '''
    Manages character categories, and converts between LaTeX symbols and numerical labels for model training and prediction.
    '''
    def __init__(self, category):
        self.category = category
        if category == "math":
            self.symbols = mathOperators
        elif category == "greek":
            self.symbols = greekChars
        else:
            raise ValueError("Invalid category")

    # Getters, no setters (fixed char sets)
    def getNumClasses(self):
        return len(self.symbols)

    def getIndex(self, symbol):
        return self.symbols.index(symbol)

    def getSymbol(self, index):
        return self.symbols[index]

    def oneHotEncoding(self, symbol):
        '''
        Converts a LaTeX symbol to a one-hot encoded array.
        '''
        ohe = np.zeros(self.getNumClasses())
        ohe[self.getIndex(symbol)] = 1
        return ohe
