## How to set up and run
source ~/miniconda3/bin/activate &&
conda create -n myenv python=3.11 &&
pip install pandas &&
pip instal numpy &&
pip install sklearn &&

## Run programs
./python3 prep_data.py && ./python3 naive_bayes.py

## Datasets file structure:
### enron1
    #train
        #spam
        #ham
    #test
        #spam
        #ham
### enron2
    #train
        #spam
        #ham
    #test
        #spam
        #ham
### enron4
    #train
        #spam
        #ham
    #test
        #spam
        #ham

