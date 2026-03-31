# Understanding Generalization in Node and Link Prediction

This repository contains code used in the experimental evluation of our paper. 
Each file is named with the question it refers to while utils.py and utils_bounds.py contain utility methods for graph generation and for the computation of generalization bounds. 

## Installation 
All packages can be installed using the requirements.txt file in this repositiory:
```
pip install -r requirements.txt
```
For a manual install you can run the following command using pip:
```
pip install torch==2.7.0 torch_geoemetric==2.7.0 POT==0.9.5 scipy==1.15.2 torchmetrics==1.7.1
```
All experiments were conducted using PyTorch 2.7.0, PyTorchGeometric 2.7.0 and Cuda Version 12.8 and Python Version 3.10

## Run
 All experiments can be run from q1_correlation.py, q2_inductive_node.py, q3_bound_computation.py by setting command-line arguments accordingly. To run the experiments simply use the commands below with the respective hyperparameters.



(Q1) correlation results computing the distance of model output and $UD^{(L)}_G$, $UD^{(L)}_S$ (saved as .npy) for the correlation plots in Figure  of our Paper: python q1_correlation.py

(Q2) inductive node classification training and testing on different sampling methods as shown in Table  of our paper: python q2_inductive_node.py 

(Q3) bound computation for selected generated graphs using the theoretical results obtained in our paper:
python q3_bound_computation.py 

Note that the script should be run with the repository being the main directory or source root.

The names of parameters in the scripts are self-explanatory and can be found at the beginning of the main() method in both files.

## Example Running
```
python q2_inductive_node.py --learning_rate 0.001 --hidden_channels 64 --root "/data" --sampling "uniform" --sampling_number 120000 --batch_sizes 32 --seed 51 --weight_decay 0 --epochs 200 --gradient_norm 1 --dataset "Cora" --dropout 0.1
```
```
python q1_correlation.py  --hidden_channels 64 --out_channels 64 --layers 1 2 3 --tasks 'node' --percent_SEAL 25 --sample_size 100  --batch_sizes 32 --seed 51 --dropout 0.1 --use_feature
```

Additionally optional flags can be used to measure runtime (--runtime_eval), load an existing model (--load_model) or using node features for SEAL in Q2 (--use_features). The flag --percent_SEAL denotes the percentage of generated links to be used in the SEAL evaluation, whereas --sample_size denotes the percentage of links used from the original graph to generate negative links. 

## Replicating our Experiments 

(Q1) Correlation results
```
python q1_correlation.py --layers 1 2 3 
        --out_channels 16 
        --hidden_channels 16 
        --seed 54 
        --tasks "SEAL" 
        --percent_SEAL  5 
        --sample_size 25 
        --dataset "Cornell" 
        --dropout 0.1 
        --use_feature 
```

(Q2) Inductive Node Sampling 
```
python q2_inductive_node.py --root . 
        --sampling "uniform" 
        --sampling_number 120000 
        --hidden_channels 64 
        --batch_sizes 32 
        --seed 54 
        --learning_rate  0.001 
        --weight_decay  0 
        --epochs 200 
        --gradient_norm  1
        --dataset "CLUSTER" 
        --dropout 0.1
```

(Q3) Bound computation
```
python q3_bound_computation.py --root .
        --layers 3
        --tasks "node"
        --hidden_channels 64 
        --batch_sizes 32 
        --seed 54 
        --dropout 0.1
        --n 500
        --p 0.0005
        --num_connect 1
        --input_dim 8
        --loss_bound 1
```


For each experiment replace the respective dataset with the name of the dataset. In addition replace ```uniform``` with ```first``` to replace the sampling strategy. For Q2 the task can be replaced by using either ```node``` or ```SEAL```. In case of Q3 replace n, p, num_connect and loss_bound with the respective values.


## License

The following code is provided using the MIT license which can be found in the license.txt file
