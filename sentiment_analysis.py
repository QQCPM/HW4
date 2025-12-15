# Import pandas library for data manipulation and loading Excel files
import pandas as pd
# Import numpy for numerical array operations
import numpy as np
# Import PyTorch for neural network operations and tensor computations
import torch
# Import neural network module from PyTorch for building the model
import torch.nn as nn
# Import optimizer module from PyTorch for training
import torch.optim as optim
# Import BertTokenizer from transformers library to tokenize text for BERT
from transformers import BertTokenizer
# Import BertModel from transformers library to get BERT embeddings
from transformers import BertModel
# Import train_test_split to divide data into training and testing sets
from sklearn.model_selection import train_test_split
# Import os module to check if files exist
import os

# Set random seed for reproducibility of results
torch.manual_seed(42)
# Set numpy random seed for reproducibility
np.random.seed(42)

# Function to convert DataFrame text to BERT embeddings
def df_to_embeddings(df, textcolname, tokenizer, embedder):
    """
    Convert text in a DataFrame column to BERT embeddings.

    Parameters:
    - df: pandas DataFrame containing the text data
    - textcolname: name of the column containing text to embed
    - tokenizer: BERT tokenizer object
    - embedder: BERT model object for generating embeddings

    Returns:
    - numpy array of embeddings, one row per text sample
    """
    # Set batch size for processing multiple texts at once
    BATCHSIZE = 20
    # Convert the text column to a Python list for easier batch processing
    x = df[textcolname].tolist()
    # Initialize the embeddings array as None 
    xarray = None
    # Find the maximum length of any tokenized text to pad all to same length
    max_cols = max([len(row) for row in x])

    # Process the texts in batches to manage memory efficiently
    for batchstart in range(0, len(x), BATCHSIZE):
        # Extract current batch of texts 
        batch = x[batchstart:batchstart + BATCHSIZE]
        # Tokenize the batch of texts using BERT tokenizer
        tokens = tokenizer.batch_encode_plus(batch)
        # Extract the token IDs from the tokenizer output
        ids = tokens.data['input_ids']
        # Extract the attention mask
        mask = tokens.data['attention_mask']
        # Pad token IDs to max_cols length with 0s so all rows have same length
        idspadded = [row + [0] * (max_cols-len(row)) for row in ids]
        # Pad attention masks to max_cols length with 0s
        maskpadded = [row + [0] * (max_cols-len(row)) for row in mask]
        # Convert padded token IDs to PyTorch tensor for BERT model input
        idtensor = torch.tensor(idspadded)
        # Convert padded attention masks to PyTorch tensor
        masktensor = torch.tensor(maskpadded)
        # Pass tensors through BERT model to get embeddings
        output = embedder(idtensor, masktensor)
        # Extract the [CLS] token embedding (index 0) which represents the whole phrase
        # The [CLS] token is the aggregated embedding of the entire input
        embedding = output.last_hidden_state[:, 0, :].squeeze()

        # On first batch, initialize the embeddings array with correct dimensions
        if (xarray is None):
            # Create array with rows=total texts, cols=embedding dimension
            xarray = np.zeros((len(x), len(embedding[0])), dtype=float)
        # Store the current batch embeddings in the appropriate rows of xarray
        # detach() removes from computation graph, numpy() converts to numpy array
        xarray[batchstart:batchstart + BATCHSIZE, :] = embedding.detach().numpy()

    # Return the complete embeddings array
    return xarray


# Define a 2-stage neural network for binary classification
class SentimentClassifier(nn.Module):
    """
    A 2-stage (2-layer) neural network for sentiment classification.
    Input: BERT embeddings (768 dimensions)
    Hidden layer: 128 neurons with ReLU activation
    Output layer: 1 neuron with sigmoid activation for binary classification
    """

    def __init__(self, input_size=768, hidden_size=128):
        """
        Initialize the neural network layers.

        Parameters:
        - input_size: dimension of input features (BERT embeddings are 768-dim)
        - hidden_size: number of neurons in hidden layer
        """
        # Call parent class constructor
        super(SentimentClassifier, self).__init__()
        # First layer: linear transformation from input_size to hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        # ReLU activation function for non-linearity
        self.relu = nn.ReLU()
        # Second layer: linear transformation from hidden_size to 1 (binary output)
        self.fc2 = nn.Linear(hidden_size, 1)
        # Sigmoid activation to convert output to probability between 0 and 1
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Forward pass through the network.

        Parameters:
        - x: input tensor (batch of embeddings)

        Returns:
        - output tensor with probabilities
        """
        # Pass input through first linear layer
        out = self.fc1(x)
        # Apply ReLU activation
        out = self.relu(out)
        # Pass through second linear layer
        out = self.fc2(out)
        # Apply sigmoid to get probability output
        out = self.sigmoid(out)
        # Return the final output
        return out


def train_model(model, X_train, y_train, epochs=50, learning_rate=0.001, batch_size=32):
    """
    Train the neural network model.

    Parameters:
    - model: the neural network model to train
    - X_train: training features (embeddings)
    - y_train: training labels (0 or 1)
    - epochs: number of training iterations through the entire dataset
    - learning_rate: step size for gradient descent
    - batch_size: number of samples per training batch

    Returns:
    - trained model
    """
    # Define Binary Cross Entropy loss function 
    criterion = nn.BCELoss()
    # Define Adam optimizer for updating weights 
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Convert training data to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    # Reshape y_train to column vector for compatibility with model output
    y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)

    # Training loop - iterate for specified number of epochs
    for epoch in range(epochs):
        # Set model to training mode
        model.train()
        # Initialize total loss for this epoch
        total_loss = 0

        # Process data in batches
        for i in range(0, len(X_train), batch_size):
            # Extract current batch of features
            batch_X = X_train_tensor[i:i+batch_size]
            # Extract current batch of labels
            batch_y = y_train_tensor[i:i+batch_size]

            # Zero the gradients from previous iteration
            optimizer.zero_grad()
            # Forward pass: compute predictions
            outputs = model(batch_X)
            # Compute loss between predictions and true labels
            loss = criterion(outputs, batch_y)
            # Backward pass: compute gradients
            loss.backward()
            # Update model weights using gradients
            optimizer.step()

            # Accumulate loss for monitoring
            total_loss += loss.item()

        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0:
            # Calculate average loss for this epoch
            avg_loss = total_loss / (len(X_train) / batch_size)
            # Print epoch number and loss
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}')

    # Return the trained model
    return model


def evaluate_model(model, X_test, y_test, text_data):
    """
    Evaluate model performance on test data.

    Parameters:
    - model: trained neural network model
    - X_test: test features (embeddings)
    - y_test: true test labels
    - text_data: original text corresponding to test samples

    Returns:
    - accuracy: classification accuracy as a float
    - misclassifications: list of tuples (text, true_label, predicted_label)
    """
    # Set model to evaluation mode 
    model.eval()
    # Convert test data to PyTorch tensors
    X_test_tensor = torch.FloatTensor(X_test)

    # Disable gradient computation for inference 
    with torch.no_grad():
        # Get model predictions
        outputs = model(X_test_tensor)
        # Convert probabilities to binary predictions (threshold at 0.5)
        predictions = (outputs.numpy() > 0.5).astype(int).flatten()

    # Calculate accuracy: proportion of correct predictions
    accuracy = np.mean(predictions == y_test)

    # Find all misclassifications
    misclassifications = []
    # Iterate through all test samples
    for i in range(len(y_test)):
        # Check if prediction doesn't match true label
        if predictions[i] != y_test[i]:
            # Store (text, true_label, predicted_label) for this misclassification
            misclassifications.append((text_data[i], y_test[i], predictions[i]))

    # Return accuracy and list of misclassifications
    return accuracy, misclassifications


# Main execution starts here
if __name__ == "__main__":
    # Print starting message
    print("=" * 80)
    print("Sentiment Analysis using BERT Embeddings and Neural Network")
    print("=" * 80)
    print()

    # Step 1: Load BERT tokenizer and model
    print("Step 1: Loading BERT tokenizer and embedding model...")
    # Load pre-trained BERT tokenizer 
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    # Load pre-trained BERT model 
    embedder = BertModel.from_pretrained('bert-base-uncased')
    # Set BERT model to evaluation mode 
    embedder.eval()
    print("BERT models loaded successfully!")
    print()

    # Step 2: Load and prepare reviews data
    print("Step 2: Loading reviews.xlsx data...")
    # Read Excel file into pandas DataFrame
    reviews_df = pd.read_excel('reviews.xlsx')
    # Print dataset information
    print(f"Loaded {len(reviews_df)} reviews")
    print(f"Favorable: {sum(reviews_df['Favorable'])} | Unfavorable: {len(reviews_df) - sum(reviews_df['Favorable'])}")
    print()

    # Step 3: Extract or load embeddings for reviews
    # Define filename for saving embeddings
    embeddings_file = 'reviews_embeddings.npy'
    # Check if embeddings file already exists
    if os.path.exists(embeddings_file):
        # If file exists, load pre-computed embeddings (much faster)
        print(f"Step 3: Loading pre-computed embeddings from {embeddings_file}...")
        # Load the numpy array from file
        X_reviews = np.load(embeddings_file)
        print(f"Embeddings loaded! Shape: {X_reviews.shape}")
    else:
        # If file doesn't exist, compute embeddings
        print("Step 3: Extracting BERT embeddings for reviews (this may take a while)...")
        # Call the df_to_embeddings function to convert text to embeddings
        X_reviews = df_to_embeddings(reviews_df, 'Text', tokenizer, embedder)
        # Save the embeddings to file for future use
        print(f"Saving embeddings to {embeddings_file} for future use...")
        np.save(embeddings_file, X_reviews)
        print(f"Embeddings extracted and saved! Shape: {X_reviews.shape}")
    # Extract the target labels (Favorable column)
    y_reviews = reviews_df['Favorable'].values
    print()

    # Step 4: Split data into training and test sets 
    print("Step 4: Splitting data into training (70%) and test (30%) sets...")
    # Use train_test_split with 30% test size and random_state for reproducibility
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X_reviews, y_reviews, np.arange(len(y_reviews)),
        test_size=0.3, random_state=42
    )
    # Print split information
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    print()

    # Step 5: Create and train the neural network model
    print("Step 5: Creating and training 2-stage neural network...")
    # Instantiate the SentimentClassifier model
    model = SentimentClassifier(input_size=768, hidden_size=128)
    # Train the model on training data
    model = train_model(model, X_train, y_train, epochs=50, learning_rate=0.001)
    print("Training completed!")
    print()

    # Step 6: Evaluate on test set
    print("Step 6: Evaluating model on test set...")
    # Get test texts for reporting misclassifications
    test_texts = reviews_df.iloc[idx_test]['Text'].values
    # Evaluate model and get accuracy and misclassifications
    test_accuracy, test_misclass = evaluate_model(model, X_test, y_test, test_texts)
    # Print test accuracy
    print(f"Test Set Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"Correctly classified: {int(test_accuracy * len(y_test))} / {len(y_test)}")
    print()

    # Report all misclassifications in required format
    print("Test Set Misclassifications:")
    print("-" * 80)
    # Iterate through all misclassifications
    for text, true_label, pred_label in test_misclass:
        # Print in format: Error: [text] should be X, was Y
        # Encode text to handle special characters that may not display in console
        try:
            print(f"Error: [{text}] should be {true_label}, was {pred_label}")
        except UnicodeEncodeError:
            # If encoding fails, replace problematic characters
            safe_text = text.encode('ascii', 'replace').decode('ascii')
            print(f"Error: [{safe_text}] should be {true_label}, was {pred_label}")
    print(f"\nTotal misclassifications: {len(test_misclass)}")
    print()

    # Step 7: Evaluate on tweets dataset
    print("=" * 80)
    print("Step 7: Evaluating model on tweets.xlsx...")
    # Read tweets Excel file
    tweets_df = pd.read_excel('tweets.xlsx')
    # Convert sentiment labels: 'Positive' -> 1, 'Negative' -> 0
    tweets_df['Favorable'] = (tweets_df['sentiment'] == 'Positive').astype(int)
    print(f"Loaded {len(tweets_df)} tweets")
    print(f"Positive: {sum(tweets_df['Favorable'])} | Negative: {len(tweets_df) - sum(tweets_df['Favorable'])}")
    print()

    # Extract or load embeddings for tweets
    # Define filename for saving tweet embeddings
    tweets_embeddings_file = 'tweets_embeddings.npy'
    # Check if embeddings file already exists
    if os.path.exists(tweets_embeddings_file):
        # If file exists, load pre-computed embeddings
        print(f"Loading pre-computed embeddings from {tweets_embeddings_file}...")
        # Load the numpy array from file
        X_tweets = np.load(tweets_embeddings_file)
        print(f"Embeddings loaded! Shape: {X_tweets.shape}")
    else:
        # If file doesn't exist, compute embeddings
        print("Extracting BERT embeddings for tweets...")
        # Call the df_to_embeddings function for tweets
        X_tweets = df_to_embeddings(tweets_df, 'text', tokenizer, embedder)
        # Save the embeddings to file for future use
        print(f"Saving embeddings to {tweets_embeddings_file} for future use...")
        np.save(tweets_embeddings_file, X_tweets)
        print(f"Embeddings extracted and saved! Shape: {X_tweets.shape}")
    # Extract labels
    y_tweets = tweets_df['Favorable'].values
    # Get tweet texts for reporting
    tweet_texts = tweets_df['text'].values
    print()

    # Evaluate model on tweets
    print("Evaluating model on tweets...")
    # Use the same model trained on reviews to classify tweets
    tweets_accuracy, tweets_misclass = evaluate_model(model, X_tweets, y_tweets, tweet_texts)
    # Print tweets accuracy
    print(f"Tweets Accuracy: {tweets_accuracy:.4f} ({tweets_accuracy*100:.2f}%)")
    print(f"Correctly classified: {int(tweets_accuracy * len(y_tweets))} / {len(y_tweets)}")
    print()

    # Report all misclassifications for tweets
    print("Tweets Misclassifications:")
    print("-" * 80)
    # Iterate through tweet misclassifications
    for text, true_label, pred_label in tweets_misclass:
        # Print in required format
        # Encode text to handle special characters (tweets often have emojis/special chars)
        try:
            print(f"Error: [{text}] should be {true_label}, was {pred_label}")
        except UnicodeEncodeError:
            # If encoding fails, replace problematic characters with '?'
            safe_text = text.encode('ascii', 'replace').decode('ascii')
            print(f"Error: [{safe_text}] should be {true_label}, was {pred_label}")
    print(f"\nTotal misclassifications: {len(tweets_misclass)}")
    print()

    # Print summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Reviews Test Set Accuracy: {test_accuracy*100:.2f}%")
    print(f"Tweets Accuracy: {tweets_accuracy*100:.2f}%")
    print("=" * 80)
