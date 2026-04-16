import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0
MASK_TARGET_IDX = -100

tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")

BOS_TOKEN = "<extra_id_0>"
BOS_ID = tokenizer.convert_tokens_to_ids(BOS_TOKEN)
EOS_ID = tokenizer.eos_token_id

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.
        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        self.split = split
        self.process_data(data_folder, split)

    def process_data(self, data_folder, split):
        data_prefix = data_folder + "/" + split

        exs = load_lines(data_prefix + ".nl")

        if split != "test":
            labels = load_lines(data_prefix + ".sql")
        else:
            labels = [None] * len(exs)

        exs = ["""SQL Schema Tables:
flight(flight_id, from_airport, to_airport, departure_time, arrival_time, flight_days, stops, airline_code, meal_code)
airport(airport_code, airport_name)
airport_service(airport_code, city_code)
city(city_code, city_name, state_code, country_name)
state(state_code, state_name)
airline(airline_code, airline_name)
aircraft(aircraft_code, aircraft_description, manufacturer)
fare(fare_id, from_airport, to_airport, round_trip_cost, fare_basis_code, restriction_code)
fare_basis(fare_basis_code, booking_class, class_type, season)
flight_stop(flight_id, stop_airport, arrival_time, departure_time)
flight_leg(flight_id, leg_number)
food_service(meal_code, meal_description)
date_day(year, month_number, day_number, day_name)
days(days_code, day_name)
time_zone(time_zone_code, time_zone_name)

Joins:
flight.from_airport = airport_service.airport_code
flight.to_airport = airport_service.airport_code
airport_service.city_code = city.city_code
city.state_code = state.state_code
flight.airline_code = airline.airline_code
flight.flight_id = flight_stop.flight_id
flight.flight_id = flight_leg.flight_id
flight.flight_id = fare.fare_id
fare.fare_basis_code = fare_basis.fare_basis_code
flight_stop.stop_airport = airport.airport_code

translate to SQL:""" + ex for ex in exs]
        # exs = ["translate to SQL: " + ex for ex in exs]
        self.encoder_inputs = tokenizer(
            exs,
            padding=False,
            truncation=True,
            return_tensors=None
        )["input_ids"]

        self.decoder_targets = []
        for label in labels:
            if label is None:
                self.decoder_targets.append(None)
            else:
                ids = tokenizer(
                    label,
                    truncation=True,
                    return_tensors=None
                )["input_ids"]

                ids = ids + [EOS_ID]
                self.decoder_targets.append(ids)

    def __len__(self):
        return len(self.encoder_inputs)

    def __getitem__(self, idx):
        return self.encoder_inputs[idx], self.decoder_targets[idx]
        
def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids = [torch.tensor(i[0]) for i in batch]
    decoder_ids = [torch.tensor(i[1]) for i in batch]

    encoder_ids = torch.nn.utils.rnn.pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_masks = (encoder_ids != PAD_IDX).long()

    decoder_inputs = [
        torch.cat([torch.tensor([BOS_ID]), ids[:-1]]) for ids in decoder_ids
    ]
    
    decoder_inputs = torch.nn.utils.rnn.pad_sequence(decoder_inputs, batch_first=True, padding_value=PAD_IDX)
    decoder_targets = torch.nn.utils.rnn.pad_sequence(decoder_ids, batch_first=True, padding_value=PAD_IDX)

    decoder_targets[decoder_targets == PAD_IDX] = MASK_TARGET_IDX

    initial_decoder_inputs = torch.full((len(batch), 1), BOS_ID, dtype=torch.long)
    return encoder_ids, encoder_masks, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids = [torch.tensor(i[0]) for i in batch]
    encoder_ids = torch.nn.utils.rnn.pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()

    initial_decoder_inputs = torch.full(
        (len(batch), 1),
        BOS_ID,
        dtype=torch.long
    )

    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    # TODO
    return train_x, train_y, dev_x, dev_y, test_x