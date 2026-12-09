import pickle
import os
import sys
import torch
from classifierModel import ClassifierModel
from characterMaps import CharMap
from classifier import trainAndSaveModel

# Tracks previously loaded classifer models
models = {}

def loadModel(category : str) -> ClassifierModel:
    '''
    Loads a classifier model from a pickled file.
    If the model file does not exist, it will train a new model and save it.
    category: str, either "math" or "greek"
    '''
    # Load correct classifier model if it hasn't been loaded yet
    if category not in models:
        if category == "math":
            filename = "math-classifier.pkl"
        elif category == "greek":
            filename = "greek-classifier.pkl"
        else:
            raise ValueError("Invalid category")

        # Train and save the classifier model if it doesn't exist
        if not os.path.exists(filename):
            with torch.enable_grad(): # Enable gradient tracking since we will now be training a model, not testing
                trainAndSaveModel(filename, category)

        with open(filename, "rb") as file:
            model = pickle.load(file)

        model = model.to("cpu")
        model.eval()
        models[category] = model

    return models[category]


@torch.no_grad()
def predict(tensor : torch.Tensor, category : str) -> str:
    '''
    Predicts the LaTeX symbol from a given input tensor using the appropriate classifier model.
    tensor: torch.Tensor, input image tensor
    category: str, either "math" or "greek"
    '''
    model = loadModel(category)
    characterMap = CharMap(category)

    # Convert the input tensor to float values & load to cpu
    tensor = tensor.float().cpu()

    # Format input for the CNN (batch=1, channels=1, height = 32 pixels, width = 32 pixels)
    tensor = tensor.reshape(1, 1, 32, 32)

    # Predict symbol
    output = model(tensor)
    index = output.argmax(dim=1).item()
    return characterMap.getSymbol(index)


def sendToKeyboard(latex : str, category : str) -> None:
    '''
    Sends the predicted LaTeX symbol to the virtual keyboard for typespace output.
    latex: str, predicted LaTeX symbol
    category: str, either "math" or "greek"
    '''

    if sys.platform != "linux":
        raise RuntimeError("Virtual keyboard requires Linux.")

    from keyOut import keyOut

    if category == "math":
        keyOut(latex, "1")
    elif category == "greek":
        keyOut(latex, "2")
    else:
        raise ValueError("Invalid category")
