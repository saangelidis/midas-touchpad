import torch.nn as nn

#
# INITIALIZE MODEL
# This classification model will be loaded into classifier.py and use the same architecture for classifying handwritten images of both math operators and greek characters.
#

class ClassifierModel(nn.Module):
    def __init__(self, numClasses : int):
        super().__init__()

        self.convolutions = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),     # Nx1x32x32 => Nx32x32x32 | convolve w/ 32 filters
            nn.BatchNorm2d(32),                             # normalize
            nn.ReLU(),                                      
            nn.MaxPool2d(2),                                # Nx32x32x32 => Nx32x16x16 | pool w/ factor 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),    # Nx32x16x16 => Nx64x16x16 | convolve w/ 64 filters  
            nn.BatchNorm2d(64),                             # normalize
            nn.ReLU(),
            nn.MaxPool2d(2)                                 # Nx64x16x16 => Nx64x8x8   | pool w/ factor 2
        )

        self.classify = nn.Sequential(
            nn.Flatten(),                                   # flatten tensor to 1 dimension
            nn.Linear(64 * 8 * 8, 512),                     # fully connected layer with 512 neurons
            nn.ReLU(),
            nn.Linear(512, 512),                            
            nn.ReLU(),
            nn.Linear(512, numClasses)                      # output is same size as num of labels we're trying to predict 
        )

    def forward(self, x):
        return self.classify(self.convolutions(x))
