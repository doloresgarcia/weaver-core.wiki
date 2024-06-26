This is an example script to train on 4 GPUS. It will log the training in wandb, you need to create and account and log in before you run this. 
You can create a conda env like in the readme or start a container as:
`export SINGULARITY_CACHEDIR=/home/mgarciam/cache`
`singularity  shell   -B /eos -B /afs  --nv docker://dologarcia/colorsinglet:v4`
Then once inside the container:

`wandb login`
`cd REPOSITORY_PATH`
you also need to create a path to store the model and weights and change the data path. 
Also, you need to create a data config file with the new leaves names of the root file, there is an example here [example data config](https://github.com/doloresgarcia/weaver-core/blob/dev_wandb/weaver/nn/data/fccee_flavtagging_edm4hep_dndx0p2.yaml)

Training script:

`torchrun --standalone --nnodes=1 --nproc_per_node=4 -m weaver.train --data-train PATH_TO_TRAIN_DATA --data-config /PATH_TO_CONFIG_FILES/config_files/CONFIG_FILE.yaml --network-config /PATH_TO_PARTICLE_TRANSFORMER/particle_transformer/networks/example_ParticleTransformer.py --model-prefix /PATH_TO_SAVE_MODEL_WEIGHTS/ --num-workers 0 --gpus 0,1,2,3 --batch-size 2048 --start-lr 1e-3 --num-epochs 40 --optimizer ranger --fetch-step 0.01 --log logs/train.log --log-wandb --wandb-displayname ND_PT_2048_ip0p2 --wandb-projectname test_project --lr-scheduler reduceplateau --backend nccl `

if running on single gpu, change `torchrun --standalone --nnodes=1 --nproc_per_node=4` to python and remove --backend nncl


`python -m weaver.train --data-train PATH_TO_TRAIN_DATA --data-config /PATH_TO_CONFIG_FILES/config_files/CONFIG_FILE.yaml --network-config /PATH_TO_PARTICLE_TRANSFORMER/particle_transformer/networks/example_ParticleTransformer.py --model-prefix /PATH_TO_SAVE_MODEL_WEIGHTS/ --num-workers 0 --gpus 0 --batch-size 10 --start-lr 1e-3 --num-epochs 40 --optimizer ranger --fetch-step 0.01 --log logs/train.log --log-wandb --wandb-displayname ND_PT_2048_ip0p2 --wandb-projectname test_project --lr-scheduler reduceplateau --backend nccl `
