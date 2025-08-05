import torch
import torch.nn as nn

class DeepClustering(nn.Module):
    """
    Implementation of the deep clustering model from the paper
    "Deep clustering: Discriminative embeddings for segmentation and separation".

    This model consists of two bi-directional LSTM layers followed by a
    fully connected layer to produce the embeddings.
    """
    def __init__(self, input_size, hidden_size, num_layers, embedding_dim, dropout=0.0):
        """
        Args:
            input_size (int): The number of expected features in the input.
            hidden_size (int): The number of features in the hidden state of the LSTMs.
            num_layers (int): The number of recurrent layers.
            embedding_dim (int): The dimensionality of the output embeddings.
            dropout (float): If non-zero, introduces a Dropout layer on the outputs of each
                           LSTM layer except the last layer, with dropout probability equal
                           to dropout.
        """
        super(DeepClustering, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding_dim = embedding_dim

        # The paper specifies two bi-directional LSTM layers.
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        # The feedforward layer to generate the embeddings.
        # The input to this layer is the output of the bi-directional LSTM,
        # so the size is 2 * hidden_size.
        self.embedding_layer = nn.Linear(hidden_size * 2, embedding_dim)

    def forward(self, x):
        """
        The forward pass of the model.

        Args:
            x (Tensor): The input tensor of shape (batch_size, sequence_length, input_size).

        Returns:
            Tensor: The output embeddings of shape (batch_size, sequence_length, embedding_dim).
        """
        # Pass the input through the LSTM layers.
        # lstm_out will have shape (batch_size, sequence_length, hidden_size * 2)
        print(x)
        lstm_out, _ = self.lstm(x)
        print(lstm_out)
        # Apply the feedforward layer to the output of the LSTM.
        # The output will be the embeddings.
        embeddings = self.embedding_layer(lstm_out)
        print(embeddings)
        # The paper uses unit-norm embeddings, so we apply L2 normalization.
        embeddings = nn.functional.normalize(embeddings, p=2, dim=-1)
        print
        return embeddings

# --- Example Usage ---
if __name__ == '__main__':
    # Hyperparameters from the paper (can be adjusted)
    # The paper computes log short-time Fourier spectral magnitudes as input features.
    # For example, if the STFT has 257 frequency bins, input_size would be 257.
    INPUT_SIZE = 257
    # The paper uses 600 hidden cells in each BLSTM layer.
    HIDDEN_SIZE = 600
    # The paper specifies two BLSTM layers.
    NUM_LAYERS = 2
    # The paper experiments with embedding dimensions from 5 to 60.
    EMBEDDING_DIM = 40
    # Dropout can be added for regularization.
    DROPOUT = 0.0

    # Create an instance of the model
    model = DeepClustering(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        embedding_dim=EMBEDDING_DIM,
        dropout=DROPOUT
    )

    print("--- Model Architecture ---")
    print(model)

    # Create a dummy input tensor to test the forward pass
    # (batch_size, sequence_length, input_features)
    # The paper segments speech into chunks of 100 frames.
    dummy_input = torch.randn(32, 100, INPUT_SIZE)

    # Get the output embeddings
    output_embeddings = model(dummy_input)

    print("\n--- Input and Output Shapes ---")
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {output_embeddings.shape}")