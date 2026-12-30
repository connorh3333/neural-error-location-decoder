Neural Error Location Decoder
Connor Hill · Texas A&M University · CSCE 636 Deep Learning

Given a noisy codeword, which positions contain large errors? I trained six neural networks to answer that question, one for each linear code. Each network uses the code’s mathematical structure to filter out the underlying signal, then refines its predictions about where errors occurred.
What counts as a correct prediction?
The decoder returns a set of zero-based positions. A sample passes only if the set includes every error with magnitude above the code’s threshold Δ and excludes every position with zero injected error. Smaller nonzero errors are optional.

For example, suppose positions 2 and 7 have large errors, position 4 has a small error, and all other positions have only background noise.
Predicted positions	Outcome	Reason
{2, 7}	Pass	Both large errors were found.
{2, 4, 7}	Pass	Including the small error is allowed.
{2}	Fail	The decoder missed position 7.
{2, 5, 7}	Fail	The decoder flagged a clean position.
Test results
I evaluated the checkpoint with the lowest validation loss for each code on 20,000 newly generated samples per code. These are the notebook’s synthetic test results, rounded to two decimal places. The course grader uses separate inputs.
Code	Positions per codeword	Sample accuracy
1	10	99.99%
2	16	100.00%
3	16	97.94%
4	20	92.18%
5	40	42.85%
6	80	3.99%
The decoder passed over 92% of samples for Codes 1–4. Performance dropped sharply for Codes 5 and 6. A single missed large error or false positive fails an entire sample, so a useful next experiment would measure those two failure rates separately. The codes also differ in structure and error patterns, so these results alone cannot isolate the effect of codeword length.
How the decoder works
1. Remove the clean signal. A clean codeword lies in the row space of its generator matrix. I use singular value decomposition to build a fixed projection onto the orthogonal complement of that space. This removes the clean component while retaining projected noise and errors.
2. Estimate error locations. The network scales the projected input by 1/Δ and passes it through three residual blocks with 256 units each. It produces one initial score per position.
3. Refine the scores. Two passes through shared layers combine the scaled input with the current probabilities and update the scores. The decoder selects positions with a final sigmoid probability of at least 0.5.
4. Train on the scoring rules. Masked binary cross-entropy penalizes missed large errors and false positives on clean positions. It ignores optional small errors, so either decision is acceptable during training.
Run in Google Colab
The notebook uses Python, NumPy, TensorFlow and Keras. The training workflow uses Google Drive for configuration data and checkpoints. Only load pickle files from trusted sources.
Train and evaluate
1. Open the Project 3 notebook in Colab and run the imports cell to mount Google Drive.
2. Place the course-provided codes_3_to_6.pkl in MyDrive/CSCE636/Project3/, or update the path in Code Configurations. The notebook defines Codes 1 and 2 directly and loads the other four from this file.
3. Run the remaining cells in order through Testing. For a quick check, reduce num_epochs and the sample counts in Training before running that cell. Use a separate save_dir to preserve existing checkpoints.
4. Review the printed test accuracies. The default output folder is MyDrive/CSCE636/Project3/final_models/. It contains a best_model_N.keras checkpoint and a history_N.json loss log for each code.
The full run uses 100 epochs and batches of 512. Each epoch generates 100,000 to 500,000 fresh training samples per code. Each model uses a fixed validation set of 20,000 samples for checkpoint selection.
Predict with saved models
To skip training, upload all six best_model_N.keras files and the matching Noisy-Codeword-Test-for-Code-N.pkl files to the Colab working directory, replacing N with 1 through 6. Run the Project 3 Grader cell on its own.

The cell writes one Decode-Results-Test-for-Code-N.pkl file per code. Each contains a list of predicted position sets in the original sample order. Match files by code number because Codes 2 and 3 both have 16 positions but use different models.
