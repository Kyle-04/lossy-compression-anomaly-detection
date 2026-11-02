import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers=1,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

    def forward(
        self,
        x,
    ):
        _, hidden = self.lstm(
            x
        )

        return hidden


class Decoder(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        num_layers=1,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        self.output = nn.Linear(
            hidden_size,
            output_size,
        )

    def forward(
        self,
        x,
        hidden,
    ):
        x, hidden = self.lstm(
            x,
            hidden,
        )

        x = self.output(
            x
        )

        return (
            x,
            hidden,
        )


class LSTMEncoderDecoder(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers=1,
    ):
        super().__init__()

        self.input_size = (
            input_size
        )

        self.encoder = Encoder(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
        )

        self.decoder = Decoder(
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=input_size,
            num_layers=num_layers,
        )

    def forward(
        self,
        x,
        teacher_forcing=True,
    ):
        hidden = self.encoder(
            x
        )

        if teacher_forcing:
            return self.forward_teacher_forcing(
                x,
                hidden,
            )

        return self.forward_autoregressive(
            x,
            hidden,
        )

    def forward_teacher_forcing(
        self,
        x,
        hidden,
    ):
        reversed_x = torch.flip(
            x,
            dims=[1],
        )

        zero_input = torch.zeros(
            x.shape[0],
            1,
            self.input_size,
            device=x.device,
            dtype=x.dtype,
        )

        decoder_inputs = torch.cat(
            [
                zero_input,
                reversed_x[
                    :,
                    :-1,
                    :
                ],
            ],
            dim=1,
        )

        reconstruction, _ = (
            self.decoder(
                decoder_inputs,
                hidden,
            )
        )

        reconstruction = torch.flip(
            reconstruction,
            dims=[1],
        )

        return reconstruction

    def forward_autoregressive(
        self,
        x,
        hidden,
    ):
        batch_size = (
            x.shape[0]
        )

        sequence_length = (
            x.shape[1]
        )

        decoder_input = torch.zeros(
            batch_size,
            1,
            self.input_size,
            device=x.device,
            dtype=x.dtype,
        )

        outputs = []

        for _ in range(
            sequence_length
        ):
            (
                decoder_output,
                hidden,
            ) = self.decoder(
                decoder_input,
                hidden,
            )

            outputs.append(
                decoder_output
            )

            decoder_input = (
                decoder_output
            )

        reconstruction = torch.cat(
            outputs,
            dim=1,
        )

        reconstruction = torch.flip(
            reconstruction,
            dims=[1],
        )

        return reconstruction
