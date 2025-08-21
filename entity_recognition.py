import glob
from pytesseract import pytesseract
from PIL import Image
import os
from datasets import Features, Sequence, Value, Dataset
from datasets import Image as Img
#from torch.utils.data import Dataset, DataLoader
from torch.utils.data import DataLoader
import torch
from transformers import (
    AutoTokenizer
)

pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
tokenizer = AutoTokenizer.from_pretrained('D:/Development/VSCode/doc_rec/tokenizer')

def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    return image, (w,h)

def normalize_bbox(bbox, size):
    return [
        int(1000 * bbox[0] / size[0]),
        int(1000 * bbox[1] / size[1]),
        int(1000 * bbox[2] / size[0]),
        int(1000 * bbox[3] / size[1]),
    ]

def extract_data_from_image(image_path):
    image = Image.open(image_path)
    data = pytesseract.image_to_data(image, lang="eng+rus", config="--psm 11 --oem 3", output_type=pytesseract.Output.DICT)
    return data

def process_image():

    images = []
    paths = []
    word_list = []
    bboxes_list = []
    
    word_sublist = []
    bboxes_sublist = []

    # Цикл для обработки всех изображений
    for file_path in glob.glob('D:/Development/VSCode/doc_rec/uploads/*.png'):
        image_basename = os.path.basename(file_path)
    
        image = Image.open(file_path)
        
        # Получение данных о распознанном тексте и координатах
        data = extract_data_from_image(file_path)
    
        # Добавление слов и координат в списки
        word_sublist = [word for word in data['text'] if word != '']
        word_list.append(word_sublist)
    
        bboxes_sublist = []
        for i in range(len(data['text'])):
            if int(data['conf'][i]) > 0:  # Пропуск низких уверенностей
                bbox = [
                    data['left'][i], 
                    data['top'][i], 
                    data['left'][i] + data['width'][i], 
                    data['top'][i] + data['height'][i]
                ]
                bboxes_sublist.append(normalize_bbox(bbox, (image.size[0], image.size[1])))
        
        bboxes_list.append(bboxes_sublist)
    
        images.append(Image.open(file_path).convert('RGB'))
        paths.append(file_path)

    dataset_dict = {
        'id': range(len(word_list)),
        'words': word_list,
        'bboxes': bboxes_list,
        'image': images,
        'path': paths
    }

    return dataset_dict

def prepare_dataset():

    dataset_dict = process_image()

    features = Features({
        'id': Value(dtype='string', id=None),
        'words': Sequence(feature=Value(dtype='string', id=None), length=-1, id=None),
        'bboxes': Sequence(feature=Sequence(feature=Value(dtype='int64', id=None), length=-1, id=None), length=-1, id=None),
        'image': Img(decode=True, id=None),
        'path': Value(dtype='string', id=None),
    })
    dataset = Dataset.from_dict(dataset_dict, features=features)

    return dataset

class CustomDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        image = example['image']
        words = example['words']
        boxes = example['bboxes']

        width, height = image.size

        bbox = []
        for word, box in zip(words, boxes):
            n_word_tokens = len(tokenizer.tokenize(word))
            bbox.extend([box] * n_word_tokens)

        cls_box = sep_box = [0, 0, 0, 0]
        bbox = [cls_box] + bbox + [sep_box]

        encoding = self.tokenizer(' '.join(words), truncation=True, max_length=512)
        sequence_length = len(encoding.input_ids)
        
        bbox = bbox[:sequence_length]
        encoding['bbox'] = bbox

        return encoding

def collate_fn(features):
    boxes = [feature['bbox'] for feature in features]

    batch = tokenizer.pad(features, padding='max_length', max_length=512)
    sequence_length = torch.tensor(batch['input_ids']).shape[1]
    batch['bbox'] = [boxes_example + [[0, 0, 0, 0]] * (sequence_length - len(boxes_example)) for boxes_example in boxes]
    batch = {k: torch.tensor(v) for k, v in batch.items()}

    return batch

def prepare_dataloader(dataset):

    lilt_dataset = CustomDataset(dataset)

    dataloader = DataLoader(lilt_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    return dataloader

def word_indices(bbox_list):

    occurrences = []
    indices = []
    for i, bbox in enumerate(bbox_list):
        if bbox not in occurrences and bbox != [0, 0, 0, 0]:
            occurrences.append(bbox)
            indices.append(i)
            
    return indices

def run_inference(dataloader, model):
    predictions = []
    
    for batch in dataloader:
        # Извлечение данных из батча
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        bboxes = batch['bbox']
        # Передача данных в модель
        outputs = model(input_ids=input_ids, bbox=bboxes, attention_mask=attention_mask)
        token_predictions = outputs.logits.argmax(-1).squeeze().tolist()
        # Получение индексов
        indices = word_indices(bboxes.squeeze().tolist())
        word_predictions = [token_predictions[i] for i in indices]
        predictions.append(word_predictions)
        
    return predictions

