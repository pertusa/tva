# Machine Learning methods for Computer Vision

As we have seen, before the deep learning era most computer vision methods used handcrafted features. The difficulty of selecting the most suitable features for a vision task has hindered the reliability of such methods for image detection, classification, and segmentation.

Nonetheless, some traditional machine learning methods have been successfully applied to computer vision. In this unit, we will examine some of them, including fixed-length image representations built from local descriptors (Bag of Words), and face detection and recognition (Viola-Jones, and Eigenfaces/Fisherfaces, which rely on the dimensionality reduction techniques PCA and LDA), which have been successfully applied in the literature.

## Bag of Features

The Bag of Features (BoF) method, also known as Bag of Words (BoW), builds a single fixed-length representation of an image from its (variable number of) local descriptors. It is inspired by the bag-of-words model often used in the context of Natural Language Processing, hence its name. Note that BoW is an *encoding* rather than a dimensionality reduction technique: the size \(k\) of the resulting vector is often larger than the dimensionality of each local descriptor (e.g., 128 for SIFT).

This section explains the BoW method formally.

Let's consider a training dataset \(D=\{x_1,\dots,x_N\}\) of \(N\) training images. Note that an image \(x_i\in D\) may contain a different number of features (keypoints and descriptors) than another image. One of the main problems of SIFT or SURF is that performing a similarity search between two images implies matching all points from one image \(x_i\) with the points of another image \(x_j\), which is a very costly procedure with a complexity \(O(NM)\), being \(N\) and \(M\) the number of keypoints of \(x_i\) and \(x_j\), respectively.  

BoW extracts a single feature vector of fixed size \(k\) for any image independently of its number of keypoints. 

<!-- Explicación: https://ai.stackexchange.com/questions/21914/what-are-bag-of-features-in-computer-vision -->

The BoW process can be divided into three steps:

1. **Feature extraction** 
   First, we extract the features (i.e., keypoints and descriptors) from all images in the training dataset \(D\). This can be done, for example, using SIFT. Let \(F=\{f_1,\dots,f_M\}\) be the set of descriptors extracted from all training images in \(D\). So, \(f_i\) may be a descriptor that belongs to any of the training examples (it is not stored to which one).

2. **Codebook generation**.
   In this step, we cluster all descriptors \(F=\{f_1,\dots,f_M\}\) into \(k\) clusters using \(k\)-means (or another clustering algorithm). Therefore, we have \(k\) clusters, each of them with a centroid \(C=\{c_1,\dots,c_k\}\). These centroids represent the main features present in the whole training dataset \(D\). In this context, they are often known as codewords or visual words (hence the name bag-of-visual-words). The set of codewords \(C\) is often called a codebook or vocabulary.

3. **Feature vector generation**.
   In this last step, given a new image \(u\notin D\), we represent \(u\) as a \(k\)-dimensional vector (where \(k\) is the number of codewords). To do that, we need to follow the following steps: 
   1) Extract the raw features from \(u\) with e.g. SIFT (as we did for the training images). Let the descriptors of \(u\) be \(U=\{u_1,\dots,u_{|U|}\}\). 
   2) Create a vector \(I\) of size \(k\) filled with zeros, where the \(i\)th element of \(I\) corresponds to the \(i\)th codeword (or cluster).
   3) For each descriptor \(u_i\), find the closest codeword (or centroid) in \(C\). Once found, increment the value at the \(j\)th position of \(I\) (i.e., initially, from zero to one), where \(j\) is the closest codeword to the descriptor \(u_i\) of the query image. The distance between \(u_i\) and any of the codewords can be computed with the Euclidean distance, for example. 

At the end of this process, we obtain a feature vector \(I\) of size \(k\) that represents a **histogram of codewords** for the query image. Here is an illustrative example of such a histogram:

![BOW](images/bow.jpg)

As can be seen, an image can be represented by a histogram of codewords. In this example, for the sake of clarity there are only 4 codewords.

Alternatively, we can use the tf-idf rather than the codeword frequency. In that case, instead of representing each image with a vector containing the frequency of the codewords, it is represented with the frequency of the codewords weighted by their presence in other images. 

<!---
### Implementation in OpenCV

With the following code, we can train a BoW codebook from the SIFT descriptors extracted from all the images in a training set:

```python
# We create a BOW instance, in this case the vocabulary will have 100 codewords
BOW = cv.BOWKMeansTrainer(100)
sift = cv.SIFT_create()

# We go through all the images extracting SIFT descriptors and adding them so we can train our BOW.
for file in imagesPath:
     image = cv.imread(file, cv.IMREAD_GRAYSCALE)
     keypoints, descriptors = sift.detectAndCompute(image, None)
     BOW.add(descriptors)

# We train the BoW to obtain the codebook (vocabulary)
vocabulary = BOW.cluster()
```

Note that you must include the path to one or more images in the `imagesPath` variable in order to run the code. 

Once the code is executed, we obtain a trained dictionary of `k=100` words. Next we can extract a descriptor and convert it into a histogram of codewords (this will be our new descriptor for that image).

```python
# We initialize the extractor, which will be based on SIFT and which will assign clusters by brute force
BOWExtractor = cv.BOWImgDescriptorExtractor(sift, cv.BFMatcher(cv.NORM_L2))

# We assign to the declared extractor the vocabulary we had trained
BOWExtractor.setVocabulary(vocabulary)

# Now we can extract the BoW feature of an image
BOWdescriptor = BOWExtractor.compute(image, sift.detect(image))

# We show the descriptor
plt.hist(BOWdescriptor[0], 100)
plt.show()
```

You can see complete code examples for training and recognition with BOW [here](https://github.com/briansrls/SIFTBOW/blob/master/SIFTBOW.py) and also [here](https://github.com/mgmacias95/Flower-Recognition/blob/master/flower.py).
--->

## Face detection

Identifying human faces in digital images is one of the first computer vision tasks in which machine learning was successfully deployed at a large scale (for example, in consumer digital cameras). 

![Face detection. Source: https://en.wikipedia.org/wiki/Face_detection#/media/File:Face_detection.jpg](images/Face_detection.jpg)

Face detection can be considered as a specific type of object detection. The goal of object detection methods is to find the bounding boxes (locations and sizes) of specific objects in an image. 

<!--
https://www.baeldung.com/cs/viola-jones-algorithm#:~:text=Viola%2DJones%20algorithm%20is%20a,primarily%20conceived%20for%20face%20detection.

https://en.wikipedia.org/wiki/Viola–Jones_object_detection_framework

https://www.cs.ubc.ca/~lowe/425/slides/13-ViolaJones.pdf

-->

### Viola-Jones

The Viola-Jones algorithm, developed by Paul Viola and Michael Jones in 2001, is a pioneering technique in computer vision for real-time face detection. It's recognized for its speed and accuracy, making it particularly suitable for applications like surveillance and web cameras. The algorithm was groundbreaking for its time, providing a robust and efficient method for real-time face detection, and its principles are still used and built upon in more modern face detection technologies.

The full paper is [in this link](https://www.cs.cmu.edu/~efros/courses/LBMV07/Papers/viola-cvpr-01.pdf), but here we are going to see a summary of its key components described in detail below:

1. **Haar Features:**
   The algorithm uses Haar-like features, which are simple rectangular patterns. These features capture the presence of oriented contrasts between different regions of an image. For example, a feature might focus on the intensity difference between the eye region and the cheek region in a face. 
   
2. **Integral image**
   The Haar features are efficiently calculated using the integral image. This representation of an image allows for the rapid calculation of the sum of pixel values in any rectangular area. In this representation, each point \((x, y)\) in the integral image contains the sum of the pixel values above and to the left of \((x, y)\), inclusive.

3. **Adaptive Boosting (AdaBoost):**
   AdaBoost is a supervised machine learning method based on boosting. In the context of the Viola-Jones algorithm, it is used to select a small number of important features from a larger set, and also to train classifiers that use these features. 

4. **Attentional Cascade:**
   The algorithm uses a cascade of classifiers to quickly discard non-facial regions in an image, thereby reducing the computational burden. Each stage of the cascade is a classifier made up of a combination of several features. Early stages use fewer features for a rough filter, effectively discarding large areas of the image where a face is unlikely to be found. Subsequent stages use more features for a finer analysis.

<!--
5. **Scaling for Multi-size Face Detection:**
   To detect faces of various sizes, the Viola-Jones algorithm scales the detection window rather than the image, efficiently searching for faces across different scales.
-->

Now, let's dive into these components:

**1. Haar features**

The Viola-Jones algorithm uses a set of features similar to Haar wavelets, which are a set of square-shaped functions. More specifically, the algorithm uses three types of Haar-like features represented in the following figure:

![Haar features](images/haar.png)

In these boxes, white represents 1, and black is -1. Therefore, when convolving a feature with a part of the image, the sum of the pixels which lie within the black rectangles is subtracted from the sum of pixels in the white rectangles.

The feature value will be around zero for “flat regions” where all the pixels have the same value. However, a large feature value will be obtained in regions where the pixels in the black and white rectangles are very different.

As shown below, the following features are very important in face detection since the eye region is darker than the cheeks, and also darker than the nose region. 

![Haar features. Source: https://www.baeldung.com/cs/viola-jones-algorithm#:~:text=Viola%2DJones%20algorithm%20is%20a,primarily%20conceived%20for%20face%20detection.](images/fig2.jpeg)


**2. Integral image**

The Haar features can be computed on an image using convolutions, but since they are  "flat" (black or white), they can also be efficiently calculated using the integral image representation. Hence, the Haar-like features can be computed very quickly using this representation.

The integral image is calculated as follows. Given a grayscale image \(I\), the integral image value \(ii(x, y)\) at the point \((x, y)\) is the sum of all the pixels above and to the left of \((x, y)\), inclusive:

$$ii(x, y)=\sum_{\substack{x^{\prime} \leq x \\ y^{\prime} \leq y}} I\left(x^{\prime}, y^{\prime}\right)$$

The integral image can be computed in a single pass over the image \(I\) with the following equation:

$$ii(x, y)=I(x, y)+ii(x, y-1)+ii(x-1, y)-ii(x-1, y-1)$$

Therefore, given an image with \(N\) pixels, the time complexity of the integral image computation is \(O(N)\).

The sum in any rectangular area requires four values of the integral image, regardless of the window size:

![Integral image. Source: https://www.baeldung.com/cs/viola-jones-algorithm#:~:text=Viola%2DJones%20algorithm%20is%20a,primarily%20conceived%20for%20face%20detection.](images/fig3.jpeg)

More specifically, the sum of pixel values within any rectangle \(ABCD\) of a Haar-like feature can be computed as:

$$\sum_{\substack{x_0<x \leq x_1 \\ y_0<y \leq y_1}} I(x, y)=ii(D)+ii(A)-ii(B)-ii(C)$$

Therefore, the calculation of the feature value for a black or white region is straightforward and very efficient, requiring only three sums. 

<!--
COJONUDO EJERCICIO: https://github.com/varunjain3/EigenFaces#1.-Viola-Jones-Face-Detection
-->

**3. Adaptive Boosting (AdaBoost)**

<!--
Buen video Adaboost (idea): https://www.youtube.com/watch?v=hfSKfuUVu9I
Mejor explicación: https://www.analyticsvidhya.com/blog/2021/03/introduction-to-adaboost-algorithm-with-python-implementation/

https://www.youtube.com/watch?v=O7J9Dl1cWmM
-->

Adaptive boosting is a boosting ensemble technique that sequentially trains weak classifiers to form a strong classifier. 

You can read [this explanation](https://www.analyticsvidhya.com/blog/2021/06/adaboost-a-brief-introduction-to-ensemble-learning/) to get an overview of the AdaBoost algorithm. Essentially, at each iteration, a weak classifier is trained using as input the dataset and assigning higher weights to data points that were wrongly predicted by previous classifiers. 

![Adaboost. Source:https://www.analyticsvidhya.com/blog/2021/03/](images/adaboost.png)

The AdaBoost algorithm has the following steps:

1. Train a model and perform inference.
2. Assign higher weights to misclassified points.
3. Train next model.
4. Repeat steps 2 and 3.
5. Get a weighted average of individual models.

Ultimately, a robust classifier is built with the weighted combination of the individual models.

In the context of Viola-Jones method, AdaBoost is used to select a small number of relevant visual features. Within any image sub-window, the total number of Haar-like features is very large (far larger than the number of pixels). In order to ensure fast classification, the learning process must exclude a large majority of the available features and focus on a small set of critical features. 

Feature selection is achieved through a simple modification of AdaBoost: The weak learner is constrained so that each weak classifier returned depends only on a single feature. As a result, each stage of the boosting process (which selects a new weak classifier) can be seen as a feature selection process. 

AdaBoost-based feature selection is very effective: according to the original paper, a single classifier built with only the best 200 features already achieves a detection rate of 95% with a false positive rate of 1 in 14,084. The final detector, described below, uses about 6,000 features in total, distributed across the stages of a cascade.

The best two features chosen are shown in the previous figure (see 1. Haar features). They are focused on the detection of the eyes and the nose.

**4. Classifier Cascades**

The Viola-Jones method uses sliding windows on the image (originally of size 24x24) and must decide, for each window, whether it contains a face. 

Nonetheless, evaluating all 6,000 features on every window would be too slow for real-time processing, so the authors found another solution. Since most pixels in an image do not correspond to faces, they devised a method to quickly detect if a window had face pixels, and discard it if not.

To achieve this, Viola-Jones employed a cascade of classifiers, also trained with AdaBoost. Instead of applying the 6,000 features per window, the features were placed in different stages in a hierarchical manner (each with its own classifier). If in the first stage, the window returns that there is no face, it is discarded and the following ones are not considered. If it passes, the second stage is applied, and this continues until the final stage is reached (if it passes all stages, then it is a face).

![Cascade of classifiers. Source: Viola-Jones paper](images/cascadehaar.jpg)

The 6,000 features were separated into 38 stages with 1, 10, 25, 25 and 50 features in the first five stages, placing the best features first. Since most windows are rejected by the first stages, on average only about 10 features are evaluated per window.

## Face recognition

A facial recognition system aims to match a human face against a dataset of faces. Such a system is typically employed to authenticate users through identity verification services, and works by pinpointing and measuring facial features from a given image.

Eigenfaces is a remarkable face recognition technique that has been widely used on devices before the deep learning emerged. We are going to describe it next. 

### Eigenfaces

[Eigenfaces](https://sites.cs.ucsb.edu/~mturk/Papers/mturk-CVPR91.pdf) is a method used in computer vision and face recognition that involves a mathematical approach to process human faces. The concept can be broken down into several key points:

1. **Principal Component Analysis (PCA)**. This is the core of eigenfaces. It is a statistical method used to reduce the dimensionality of large datasets while preserving most of the variance in the data. PCA identifies the directions (principal components) in which the data varies the most.

2. **Application to faces**. In the context of face recognition, each face image is converted into a vector of pixel values. These vectors form a high-dimensional dataset. PCA is applied to this dataset to identify the principal components. These components are essentially the eigenfaces, which are a set of standardised face images. Any face can be approximated by a combination of these eigenfaces, so each face in the dataset can be represented as a weighted sum of eigenfaces. The weights indicate how much each eigenface contributes to the particular face image.

3. **Face Recognition**. During training, a dataset of faces is used to compute the eigenfaces and the weights for each known face. For recognition, the same process is applied to a new face image to obtain its weights. The new face is then compared to the known faces by measuring the similarity in their weights.

Here you can see some examples of eigenfaces:

 ![Eigenfaces. Source: https://en.wikipedia.org/wiki/Eigenface](images/Eigenfaces.png)

Any human face can be considered to be a combination of these standard eigenfaces. For example, one's face might be composed of the average face plus 10% from eigenface 1, 55% from eigenface 2, and even −3% from eigenface 3. (These percentages are just an intuitive way of describing the weights; in practice, the weights are projection coefficients that are not bounded nor required to add up to 100%.) Remarkably, it does not take many eigenfaces combined together to achieve a fair approximation of most faces. 


**Methodology**

To better understand the eigenfaces method, in this section we follow the [explanation from Adrian Rosebrock](https://pyimagesearch.com/2021/05/10/opencv-eigenfaces-for-face-recognition/) that is summarized next.

 To train the eigenfaces algorithm, we need to form a single vector from the image. This is accomplished by flattening each image into a \(K^2\)-dim vector. All we have done here is taken a \(K×K\) image and concatenated all of the rows together, forming a single and long \(K^2\) list of grayscale pixel intensities.

![Eigenfaces flattening](images/eigenfaces_face_flatten.png)

After each image in the dataset has been flattened, we form a matrix of flattened images, where \(Z\) is the total number of images in our dataset:

![Eigenfaces training set matrix](images/eigenfaces_image_matrix.png)

Our entire training set is now contained in a single matrix, \(M\).

Given this matrix \(M\), we are now ready to apply **Principal Component Analysis (PCA)**, the cornerstone of the Eigenfaces algorithm.

A complete review associated with the linear algebra underlying PCA is outside the scope of this lesson (for a detailed review of the algorithm, please see [Andrew Ng’s discussion on the topic](https://www.coursera.org/learn/machine-learning)), but the general outline of the algorithm follows:

1. Compute the mean \(\mu_{i}\) of each column in the matrix, giving us the average pixel intensity value for every \((x, y)\)-coordinate in the image dataset.
2. Subtract the \(\mu_{i}\) from each column \(c_{i}\). This is called mean centering the data and is a required step when performing PCA.
3. Now that our matrix \(M\) has been mean centered, compute the covariance matrix.
4. Perform an eigenvalue decomposition on the covariance matrix to get the eigenvalues \(\lambda_{i}\) and eigenvectors \(\mathbf{X_{i}}\).
5. Sort \(\mathbf{X_{i}}\) by \(\lambda_{i}\), largest to smallest (since the covariance matrix is positive semidefinite, all its eigenvalues are non-negative).
6. Take the top \(N\) eigenvectors with the largest corresponding eigenvalues.
7. Transform the mean-centered input data by projecting (i.e., taking the dot product) it onto the space created by the top \(N\) eigenvectors. **These eigenvectors are called our eigenfaces.**

Before we perform actual face identification using the Eigenfaces algorithm, let’s actually discuss these eigenface representations:

![Eigenfaces matrix](images/eigenfaces_decomp_matrix.png)

After applying an eigenvalue decomposition to the covariance matrix of \(M\) (or, equivalently, a Singular Value Decomposition of the mean-centered \(M\)), we are left with a matrix \(V\), containing \(N\) rows (our eigenvectors) each of dimensionality \(K^{2}\).

Each row in the matrix above is an eigenface with \(K^{2}\) entries — exactly like our original image.

What does this mean? Well, since each of these eigenface representations is actually a \(K^{2}\) vector, we can reshape it into a \(K\times K\) bitmap:

![Eigenfaces mean and components](images/eigenfaces_mean_and_components.png)

The image on the left is simply the average of all faces in our dataset, while the figures on the right show the most prominent deviations from the mean in our face dataset.

This can be thought of as a visualization of the dimension in which people’s faces differ the most. Note that the values of an eigenface can be positive or negative and, for visualization, they are rescaled to the range of grey levels. Therefore, both very light and very dark regions indicate pixels that contribute strongly to that component (with opposite signs), whereas mid-grey regions correspond to little or no contribution. Here, we can see that our eigenface representation captures considerable variance in the eyes, hair, nose, lips, and cheek structure.

**Identifying faces using Eigenfaces**

Given our eigenface vectors, we can represent a new face by first subtracting the mean face \(\mu\) from the (flattened) input face image \(x\), and then taking the dot product between the result and each of the \(N\) eigenfaces. In matrix form, the weight vector of the face is \(w = V(x-\mu)\). This allows us to represent each face as the mean face plus a linear combination of principal components:

Query Face = Mean face + 0.36 · Eigenface #1 − 0.08 · Eigenface #2 + … + 0.21 · Eigenface \(N\)

The use of PCA to represent faces in a low-dimensional space was first proposed by Sirovich and Kirby (1987). Building on this idea, [Turk and Pentland (1991)](https://sites.cs.ucsb.edu/~mturk/Papers/mturk-CVPR91.pdf) proposed the Eigenfaces method for face recognition, in which faces are identified by taking the Euclidean distance between their projected eigenface representations. This is, in essence, a nearest neighbor (1-NN) classifier:

![Eigenfaces face distances](images/eigenfaces_face_distances.png)

The smaller the Euclidean distance (denoted as the function \(d\)), the more similar the two faces are — the overall identification is found by taking the label associated with the face with the smallest Euclidean distance.

For example, in the previous figure the top image pair has a distance of 0 because the two faces are identical (i.e., the same image).

The middle image pair has a distance of 0.07 — while the images are different they contain the same face.

The third image pair has a much larger distance (9.81), indicating that the two faces presented to the Eigenfaces algorithm are not the same person.

In practice, we often do not rely on a simple nearest neighbor algorithm for identification. Accuracy can be increased by using more advanced machine learning algorithms, such as Support Vector Machines (SVMs), Random Forests, etc. 

**Discussion**

Eigenfaces was one of the first successful applications of PCA for face recognition and established the foundation for more sophisticated methods in computer vision and pattern recognition.

Since a person's face is not represented by a digital photograph, but instead as a list of values (one for each eigenface in the database), significantly less space is needed for each face. Therefore, one of the main advantages of this method is efficiency: Reducing faces to weights on eigenfaces significantly reduces the amount of data to be processed. Another strength is that eigenfaces can generalize well to new faces not seen during training.

However, eigenfaces also have some limitations. The method may struggle with variations in lighting, facial expressions, and pose. Also, it relies on a good alignment of faces in the images.

<!--

Recognition: EigenFaces (+ Fisherfaces?)

https://en.wikipedia.org/wiki/Eigenface

http://www.scholarpedia.org/article/Eigenfaces

Para ejercicio: https://github.com/varunjain3/EigenFaces/blob/master/EigenFace_Method.ipynb

-->

Various extensions have been made to this approach. The [eigenfeatures](https://ieeexplore.ieee.org/abstract/document/531802) method combines facial metrics (measuring distance between facial features) with the eigenface representation. Fisherfaces, described next, use linear discriminant analysis (LDA) and are less sensitive to variations in lighting and facial expression.

### Fisherfaces

[Fisherfaces](https://cseweb.ucsd.edu/classes/wi14/cse152-a/fisherface-pami97.pdf) were proposed by Belhumeur, Hespanha and Kriegman in 1997 to address the main weakness of eigenfaces.

**Motivation**

PCA is an *unsupervised* method: it finds the directions of maximum variance of the whole dataset, without using the identity labels of the faces. However, not all variance is useful for recognition. Much of the variation between face images is due to changes in lighting or facial expression, and these changes can be larger than the differences between two different people. As a consequence, the main eigenfaces often capture illumination rather than identity. In fact, Belhumeur et al. observed that discarding the first three principal components improves the robustness of eigenfaces to lighting changes, although some useful information may also be lost.

Fisherfaces take a *supervised* approach instead: since the training images are labeled with the identity of each person, we can look for the projection that best **separates the classes** (people), rather than the one that best represents the data.

**Linear Discriminant Analysis (LDA)**

LDA, also known as Fisher's Linear Discriminant (hence the name of the method), looks for a projection in which samples of the same class are close together and samples of different classes are far apart. Let us assume that we have \(C\) classes (people), where class \(c\) contains \(n_c\) flattened face images with mean \(\mu_c\), and let \(\mu\) be the mean of all the images. We define two scatter matrices:

- The **between-class scatter matrix**, which measures how far the class means are from each other:

$$S_B=\sum_{c=1}^{C} n_c\,(\mu_c-\mu)(\mu_c-\mu)^T$$

- The **within-class scatter matrix**, which measures how spread out the images of each class are around their own mean:

$$S_W=\sum_{c=1}^{C}\sum_{x \in \text{class } c}(x-\mu_c)(x-\mu_c)^T$$

LDA searches for the projection matrix \(W\) that maximizes the ratio between the between-class and the within-class scatter of the projected samples:

$$W_{opt}=\arg\max_{W}\frac{\left|W^T S_B W\right|}{\left|W^T S_W W\right|}$$

The columns of \(W_{opt}\) are the eigenvectors of the generalized eigenvalue problem \(S_B w_i=\lambda_i S_W w_i\) with the largest eigenvalues. Since \(S_B\) is built from \(C\) class means, its rank is at most \(C-1\), so LDA yields **at most \(C-1\) useful projection directions**. Reshaped as images, these vectors are called **fisherfaces**.

**The small sample size problem**

In face recognition, the number of training images \(Z\) is much smaller than the number of pixels \(K^2\). Therefore, the \(K^2 \times K^2\) matrix \(S_W\) has rank at most \(Z-C\) and is singular, so the LDA problem above cannot be solved directly. Fisherfaces overcome this issue with a two-step projection:

1. Apply PCA to reduce the dimensionality of the images to \(Z-C\), so that the within-class scatter matrix becomes non-singular.
2. Apply LDA in the reduced space to obtain at most \(C-1\) dimensions.

The final projection is the composition of both steps: \(W_{opt}^T=W_{lda}^T\,W_{pca}^T\).

**Recognition**

Recognition is performed exactly as with eigenfaces: the mean face is subtracted from the query image, the result is projected onto the fisherfaces, and the projected vector is compared with the projections of the known faces, for example using a nearest neighbor classifier.

**Discussion**

In the experiments of Belhumeur et al., Fisherfaces obtained much lower error rates than eigenfaces on datasets with strong variations in lighting and facial expression. In addition, the representation is very compact, since it has at most \(C-1\) dimensions.

On the other hand, Fisherfaces require several training images per person, ideally covering the variations (e.g., lighting conditions) expected at test time, since LDA learns which variations should be ignored from the within-class scatter. Like eigenfaces, it is a linear method that relies on well-aligned faces, and it does not handle large changes in pose.

Both methods are available in OpenCV (in the `face` module of `opencv-contrib-python`) through `cv2.face.EigenFaceRecognizer_create()` and `cv2.face.FisherFaceRecognizer_create()`.
