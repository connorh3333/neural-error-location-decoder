# Neural Error Location Decoder

**Connor Hill | Texas A&M University | CSCE 636 – Deep Learning**

## Project Overview

This project explores the application of deep neural networks to error detection in noisy linear codewords. The objective is to accurately identify the locations of large errors within transmitted data while accounting for background noise and smaller errors.

I developed and trained six independent neural networks, each designed to handle a different linear code configuration. The models combine mathematical projection techniques, residual neural networks, and iterative prediction refinement to identify error locations.

The project investigates how effectively neural networks can learn complex error patterns across codewords of increasing dimensionality.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Google Colab
- Google Drive
- Pickle

## Technical Concepts

- Deep Neural Networks (DNNs)
- Residual Neural Networks
- Iterative Prediction Refinement
- Singular Value Decomposition (SVD)
- Orthogonal Projection
- Masked Binary Cross-Entropy
- Synthetic Data Generation
- Multi-Label Classification
- Model Checkpointing

## Problem Description

Each input consists of a noisy codeword containing a combination of the following components.

- An original encoded message
- Background noise
- Errors of varying magnitudes

The neural network must identify the positions containing significant errors while avoiding false positives.

A prediction is considered correct when all of the following conditions are satisfied.

- Every error with a magnitude greater than the specified threshold Δ is identified.
- No position containing zero injected error is identified.
- Smaller nonzero errors may be included or excluded without penalty.

### Example

Suppose positions 2 and 7 contain large errors, position 4 contains a small error, and all remaining positions contain only background noise.

| Predicted Error Locations | Result | Explanation |
|---------------------------|--------|-------------|
| `{2, 7}` | Correct | Both large errors are identified. |
| `{2, 4, 7}` | Correct | Including the smaller error is permitted. |
| `{2}` | Incorrect | The large error at position 7 is missed. |
| `{2, 5, 7}` | Incorrect | Position 5 is incorrectly classified as an error. |

## Neural Network Architecture

The decoder consists of several stages designed to progressively identify and refine predicted error locations.

### 1. Orthogonal Projection

A clean codeword lies within the row space of its generator matrix.

Using Singular Value Decomposition (SVD), I construct an orthogonal projection matrix that removes the clean codeword component from the input.

This allows the neural network to focus on the remaining projected noise and error patterns.

### 2. Input Normalization

The projected input is scaled by the error threshold Δ to improve consistency across different code configurations.

### 3. Residual Neural Network

The normalized input is processed through a fully connected neural network containing the following components.

- An initial dense layer with 256 neurons
- Three residual blocks
- ReLU activation functions
- Skip connections
- An output layer producing an initial score for each position

The residual connections allow the network to learn incremental transformations while preserving information from previous layers.

### 4. Iterative Prediction Refinement

The network performs two additional refinement passes following its initial prediction.

During each refinement iteration, the network:

1. Converts its current predictions into probabilities.
2. Combines those probabilities with the normalized input.
3. Processes the combined information through shared dense layers.
4. Calculates adjustments to its previous predictions.
5. Updates its predicted error scores.

The final sigmoid activation produces an independent probability for each possible error location.

Positions with probabilities greater than or equal to 0.5 are classified as predicted error locations.

### 5. Custom Loss Function

I implemented a masked binary cross-entropy loss function to accommodate the project's specific classification requirements.

The loss function distinguishes between three categories of positions.

| Position Type | Training Target |
|---------------|-----------------|
| Large error | 1 |
| No injected error | 0 |
| Small nonzero error | Ignored |

This allows the network to learn the required classifications without being penalized for predictions involving optional error locations.

## Data Generation

Training data is generated synthetically using generator matrices, randomly sampled messages, background noise, and injected errors.

### Codes 1–2

- Randomly generated message values
- Uniformly distributed background noise
- Between zero and three injected errors per sample

### Codes 3–6

Two groups of training samples are generated for each code.

- **Group I:** All injected errors have magnitudes greater than Δ.
- **Group II:** Smaller nonzero errors are permitted, provided at least one error exceeds Δ.

The two groups are combined and shuffled before training.

New training data is generated during every epoch to expose the neural networks to a wider variety of error patterns.

## Training Configuration

Each code is assigned an independent neural network and trained separately.

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 100 |
| Batch Size | 512 |
| Hidden Layer Width | 256 |
| Residual Blocks | 3 |
| Prediction Stages | 3 |
| Validation Samples | 20,000 per code |
| Evaluation Samples | 20,000 per code |
| Test Samples | 20,000 per code |
| Classification Threshold | 0.5 |
| Loss Function | Masked Binary Cross-Entropy |

### Training Samples Per Epoch

| Code | Codeword Length | Training Samples |
|------|-----------------|------------------|
| Code 1 | 10 | 100,000 |
| Code 2 | 16 | 100,000 |
| Code 3 | 16 | 200,000 |
| Code 4 | 20 | 300,000 |
| Code 5 | 40 | 400,000 |
| Code 6 | 80 | 500,000 |

A fixed validation dataset is maintained for each code throughout training.

Model checkpoints are saved whenever a network achieves a new minimum validation loss. The best-performing checkpoint for each code is subsequently used for evaluation and testing.

## Experimental Results

The following results were obtained using independently generated synthetic test datasets containing 20,000 samples per code.

| Code | Codeword Length | Test Accuracy |
|------|-----------------|---------------|
| Code 1 | 10 | **99.99%** |
| Code 2 | 16 | **100.00%** |
| Code 3 | 16 | **97.94%** |
| Code 4 | 20 | **92.18%** |
| Code 5 | 40 | **42.85%** |
| Code 6 | 80 | **3.99%** |

### Evaluation Metric

Accuracy is measured at the complete sample level.

A single missed large error or incorrectly identified clean position causes the entire sample to be classified as incorrect.

This provides a stricter evaluation metric than calculating the average classification accuracy of individual positions.

### Results Analysis

The neural networks achieved strong performance across Codes 1–4, with all four models exceeding 92% test accuracy.

Codes 5 and 6 presented substantially greater challenges. The increased number of possible error locations, combined with differences in code structure and error patterns, created a more difficult classification problem.

The performance decline highlights an important limitation of the current architecture and provides opportunities for further experimentation.

Additional analysis would be necessary to determine the individual contributions of dimensionality, code structure, and error distribution to the observed performance differences.

## Installation and Execution

### Requirements

- Python
- TensorFlow
- Keras
- NumPy
- Google Colab
- Google Drive

The required Python packages can be installed using:

    pip install tensorflow numpy

### Running the Project

1. Clone the repository.

       git clone https://github.com/connorh3333/neural-error-location-decoder.git

2. Open the Jupyter notebook in Google Colab.

3. Mount Google Drive using the provided imports cell.

4. Ensure the course-provided configuration file `codes_3_to_6.pkl` is located in the following directory, or update the corresponding file path in the notebook.

       /content/drive/MyDrive/CSCE636/Project3/

5. Execute the notebook cells in sequential order.

6. Train the six neural networks.

7. Evaluate the best saved checkpoints using the evaluation and testing cells.

The generator matrices for Codes 1 and 2 are defined directly within the notebook. Codes 3–6 require the external configuration file.

For a shorter experimental run, the number of epochs and generated training samples can be reduced within the training configuration.

## Saved Models

The trained neural networks are saved in the Keras model format.

    final_models/
    ├── best_model_1.keras
    ├── best_model_2.keras
    ├── best_model_3.keras
    ├── best_model_4.keras
    ├── best_model_5.keras
    └── best_model_6.keras

Training and validation loss histories are also saved as JSON files for subsequent analysis.

The notebook supports loading previously trained models to generate predictions without requiring retraining.

## Future Improvements

Potential areas for further research and development include:

- Improving classification accuracy for higher-dimensional codewords.
- Experimenting with alternative neural network architectures.
- Investigating attention mechanisms for identifying relationships between error locations.
- Exploring additional iterative refinement strategies.
- Performing systematic hyperparameter optimization.
- Evaluating alternative loss functions.
- Measuring false-positive and false-negative rates independently.
- Comparing neural decoding approaches with traditional error detection algorithms.

## Skills Demonstrated

- Neural network design and implementation
- Custom loss function development
- Mathematical modeling
- Synthetic dataset generation
- Machine learning experimentation
- Model training and evaluation
- Numerical linear algebra
- Multi-label classification
- Model checkpointing and persistence
- Performance analysis

## Author

**Connor Hill**

Graduate Student  
Texas A&M University

- GitHub: [connorh3333](https://github.com/connorh3333)

## Academic Background

This project was developed as part of CSCE 636 – Deep Learning at Texas A&M University.

The project explores the application of deep learning techniques to error detection and demonstrates the integration of mathematical methods with neural network architectures.
