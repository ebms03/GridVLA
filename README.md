# VLA

Goal is to navigate to a target on a grid world.

Example: target is the yellow diagonal bar

![0](/sampe_episodes/small/img0.png)
![1](/sampe_episodes/small/img1.png)
![2](/sampe_episodes/small/img2.png)
![3](/sampe_episodes/small/img3.png)
![4](/sampe_episodes/small/img4.png)
![5](/sampe_episodes/small/img5.png)
![6](/sampe_episodes/small/img6.png)

Some color/shape combinations (`sim.objects.HELD_OUT_OBJECTS`) never appear during training and are used to test if the model can generalize color/shape combinations.

## Model

The vision part uses strided convolution to downsample the sprites into a feature map  
The language part makes FiLM weights directly from an embedding layer  
The action part compresses the modulated feature channels and flattens, feeding the result into an MLP

## Training

Trained with Q-learning using a soft-update target network for bootstrapping and a decently sized replay buffer; larger batch sizes have been training more easily

Auxiliary classifiers helped close most of the generalization gap

Forcing training environments to contain at least one distractor with same color as the target and at least one distractor with same shape as the target helped the agent not get stuck in trickier evaluation environments

## Results

Eval on 100k env steps  
avg 5 steps per env  
~ 20k episodes

12.5% of objects are held out  
~ 2500 full episodes with held out target

-> 94% success rate given held out target

``---- summary best_held_out_eval_success=0.941 ``