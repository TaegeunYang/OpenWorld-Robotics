#!/bin/bash

url="http://files.is.tue.mpg.de/sintel/MPI-Sintel-complete.zip"
file="MPI-Sintel-complete.zip"

# Check if the file already exists
if [ ! -f "$file" ]; then
    # Download file if it does not exist
    wget $url
fi

unzip $file -d "sintel_raw"
mkdir sintel_benchmark
mkdir sintel_benchmark/ground-truth
cp -r sintel_raw/training/flow sintel_benchmark/ground-truth/flow
cp -r sintel_raw/training/final sintel_benchmark/ground-truth/frame

echo "Done"