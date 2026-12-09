import pickle as pkl
import os
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import MulticlassPrecision, MulticlassRecall, MulticlassF1Score
from classifierModel import ClassifierModel # Our created ClassifierModel class
from characterMaps import CharMap # Our created CharMap class

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

def buildDataset(csvPath : str, characterMap : CharMap):
    '''
    Builds a training or testing dataset from a HASYv2 CSV file.
    Filters images by the selected character category and converts the images and labels into tensors.
    csvPath: str, path to the training or testing CSV file
    characterMap: CharMap object for the selected character category
    '''
    df = pd.read_csv(csvPath)
    dataset = df[df['latex'].isin(characterMap.symbols)] # Filter the dataset to only include the selected char category

    inputs = np.zeros((len(dataset),32,32)) # 3D array
    labels = np.zeros((len(dataset),characterMap.getNumClasses()))
    for index, imgPath in enumerate(dataset['path']):
        # read image
        image = cv2.imread(f"data/{imgPath[6:]}", cv2.IMREAD_GRAYSCALE)
        inputs[index] = image
    for index, latex in enumerate(dataset['latex']):
        labels[index] = characterMap.oneHotEncoding(latex)

    X = torch.from_numpy(inputs).float().unsqueeze(1) / 255.0 # not rgb --> normalize to [0,1]
    y = torch.from_numpy(labels.argmax(axis=1)).long()

    return TensorDataset(X, y)


error = nn.CrossEntropyLoss() # loss function


def trainEpoch(model : ClassifierModel, trainLoader : DataLoader, optimizer : torch.optim.Adam):
    '''
    Trains a given classifier model for one epoch.
    model: ClassifierModel()
    trainLoader: DataLoader, batch size 64
    optimizer: torch.optim.Adam
    '''
    model.train()
    totalLoss, correct, n = 0, 0, 0

    for images, labels in trainLoader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad() # used in training to reset gradients before backpropagation
        outputs = model(images)
        loss = error(outputs, labels)
        loss.backward()
        optimizer.step()

        totalLoss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        n += labels.size(0)
    return totalLoss / n, correct / n


@torch.no_grad() # used in testing because we want to disable gradient tracking during evaluation
def evaluate(model : ClassifierModel, testLoader : DataLoader, characterMap : CharMap, detailed=False):
    '''
    Evaluates a classifier model on accuracy, precision, recall, and F1 score.
    model: ClassifierModel()
    testLoader: DataLoader, batch size 64
    characterMap: CharMap
    '''
    model.eval()
    correct, n = 0, 0

    # numClasses is the length of the characterMap.symbols list (either mathOperators or greekChars)
    numClasses = characterMap.getNumClasses()

    # Evaluation metric classes in torchmetrics
    precision = MulticlassPrecision(num_classes=numClasses, average='macro').to(device)
    recall = MulticlassRecall(num_classes=numClasses, average='macro').to(device)
    f1 = MulticlassF1Score(num_classes=numClasses, average='macro').to(device)

    for images, labels in testLoader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        predictions = outputs.argmax(1)

        correct += (predictions == labels).sum().item()
        n += labels.size(0)

        # Update detailed evaluation metrics outside of just accuracy
        if detailed:
            precision.update(predictions, labels)
            recall.update(predictions, labels)
            f1.update(predictions, labels)

    accuracy = correct / n
    if detailed: 
        return (accuracy, precision.compute().item(), recall.compute().item(), f1.compute().item())
    else:
        return accuracy


def trainAndSaveModel(pickle_model_path : str, category : str):
    '''
    Trains a ClassifierModel on all ten dataset folds and saves it in binary pickled form.
    Only reached if the pickled model file does not exist.
    pickle_model_path: str
    category: str, either "math" or "greek"
    '''
    characterMap = CharMap(category)
    # Training & testing metrics 
    foldAccuracies = []
    foldPrecisions = []
    foldRecalls = []
    foldF1s = []

    for fold in range(1,11): # Ten folds of train/test data in the HASYv2 dataset
        print(f"\nFold {fold}:")

        # Call helper function buildDataset to pair input images with labels
        trainDataset = buildDataset(f"data/classification-task/fold-{fold}/train.csv", characterMap)
        testDataset = buildDataset(f"data/classification-task/fold-{fold}/test.csv", characterMap)

        # Split into batches for training/testing
        trainLoader = DataLoader(trainDataset, batch_size=64, shuffle=True) 
        testLoader = DataLoader(testDataset, batch_size=64, shuffle=False) 

        # ClassifierModel class created from the number of characters in the category (math or greek)
        model = ClassifierModel(characterMap.getNumClasses()).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)   # hyperparam. optimizer

        for epoch in range(1,11): # Ten epochs per fold, our chosen optimal amount through trial and error of maximizing accuracy and reducing overfitting
            loss, train_acc = trainEpoch(model, trainLoader, optimizer)
            test_acc = evaluate(model, testLoader, characterMap)
            print(f"Epoch {epoch:2d} - loss {loss:.3f} - train {train_acc:.2%} - test {test_acc:.2%}")
        
        # Compute and store fold metrics before iterating to the next one
        test_acc, precision, recall, f1 = evaluate(model, testLoader, characterMap, detailed=True)
        foldAccuracies.append(test_acc)
        foldPrecisions.append(precision)
        foldRecalls.append(recall)
        foldF1s.append(f1)

        # Print fold results
        print(f"\nFold {fold} Final Results:")
        print(f"Accuracy:  {test_acc:.2%}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall:    {recall:.2%}")
        print(f"F1 Score:  {f1:.2%}")

    # Pickle the Fold 10 model to the already-selected file path
    model = model.cpu()
    model.eval()

    with open(pickle_model_path, 'wb') as mc:
        pkl.dump(model, mc)

    print("Model saved to", pickle_model_path)

def main():
    '''
    Train and save the math and greek classifiers if their corresponding PKL files do not already exist.
    '''

    for category in ["math", "greek"]:
        pickle_model_path = f"{category}-classifier.pkl"

        if not os.path.exists(pickle_model_path):
            print(f"\nTraining {category} classifier...")
            trainAndSaveModel(pickle_model_path, category)
        else:
            print(f"{pickle_model_path} already exists. Skipping training.")

if __name__ == "__main__":
    main()

