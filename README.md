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
The language part makes FiLM weights from embedding/linear layers
The action part collapses the modulated feature channels to 1xNxN and flattens it, feeding the result into an MLP
