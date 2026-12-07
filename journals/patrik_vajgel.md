# Patrik Vajgel — Project Journal

## Week 47/48

My task for sprint review 1 was to focus on sensor drift. I was not familiar with this concept, so I took some time to research it, and then analyze the data. As far as I am aware, sensor drift is the concept of a change in calibration for a sensor, which leads to different readings over time. The dataset consists of 3 different numeric measurements: temperature, vibration, and rpm. I started by investigating changes in temperature and vibration over time. I noticed that they steadily increase over time in a cycle that lasts around a month, then reset to some baseline. I suspected that this was not a case of sensor drift, but a change in data over time. I then noticed that this was also the case with pressure and power. Then I realized that this was simulating a scheduled maintenance, when remaining useful hours dropped below some value. I have therefore decided to leave it be for now, and gain insight from the sprint review.

RPM was a bit more tricky. When graphing it, I immediately noticed 2 sudden jumps in distribution. This is where the bulk of my time went: how do I detect this jump? I looked into the KS test, a way to see if 2 different distributions align, I researched the EMWA, a way to calculate averages with the most recent measurement having a higher priority. However, I realised I might have overcomplicating it a bit. I realized that normalization might be the answer: assuming that the first period (the one before the first jump) is the baseline, then we can simply calculate the std, and mean from this. Then we can split the dataset into the 2 jumps, calculate their std and mean, normalize them, but then unnormalize it using the baseline's std and mean. This basically changes the distribution of the measurements back to the baseline. Assuming this is the correct approach, a simple procedure will be introduced. Get the new batch's std and mean, normalize, and unnormalize with the baseline values. This completely eliminates the drift. 

I then found a way to automatically detect drift: finding the biggest reduction in a sum of squared errors. How the algorithm works is that it tries every way to split the dataset, calculates the mean of each, and then finds the squared residual from that mean for each segment. Then, it subtracts it from the residual of SSE of the entire set. The smallest reduction then becomes the most likely split for a jump. This approach allows me to detect splits without ML, and I am planning to add a way to recursively detect splits until a stopping value is reached.

I have now implemented a way to automatically split the data along the most likely sensor drift, so I will start with the actual implementation next week.

I have now noticed that temperature contains the same jumps, but much more subtle. More investigation will be done.

## Week 49

I have started implementing the final artifact. I plan to keep it modular, in case I find a way to improve the detection/correction of data drift. Right now, I am planning to use the SSE error minimization, but I will try a KS test as well, to see if I can improve the detection, since the detection is off by a few data points due to the high variance of the data.

I have done a preliminary implementation, but it has not been approved and pushed yet. 

I have started on the task of documenting the testing done in the repo. This includes the unit tests, API tests, test coverage. 