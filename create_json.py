import json
from fuzzywuzzy import process
from procedures.img_to_table import doc_table_ocr, table_recognition
import io
import os

def load_image_to_bytesio(path):
    with open(path, 'rb') as f:
        image_bytes = f.read()
    return io.BytesIO(image_bytes)

def merge_coordinates(coords):

    min_x = min(coord[0] for coord in coords)
    min_y = min(coord[1] for coord in coords)
    max_x = max(coord[2] for coord in coords)
    max_y = max(coord[3] for coord in coords)
    
    return [min_x, min_y, max_x, max_y]

def get_document_type(header):
    # Словарь с типами документов и их заголовками
    document_types = {
        "Счет на оплату": "Payment",
        "НАКЛАДНАЯ НА ОТПУСК ЗАПАСОВ НА СТОРОНУ": "InventoryRelease",
        "АКТ ВЫПОЛНЕННЫХ РАБОТ (ОКАЗАННЫХ УСЛУГ)": "WorkComplete",
        "ПРИХОДНЫЙ ОРДЕР ЗАПАСОВ": "ReceiptOrder",
    }
    
    closest_match = process.extractOne(header, document_types.keys())
    
    if closest_match:
        return document_types[closest_match[0]]
    
    return "Unknown"

def get_cell_type(header):
    # Словарь с типами документов и их заголовками
    cell_types = {
        "№": "RowNum",
        "Номер по порядку": "RowNum",
        "Код": "ItemId",
        "Номенклатурный номер": "ItemId",     
        "Наименование": "Item",
        "Номенклатура": "Item",
        "Кол-во": "Quantity",
        "Количество": "Quantity",
        "подлежит отпуску": "Quantity",
        "отпущено": "Quantity", 
        "Ед": "Unit",
        "Ед.": "Unit",
        "Единица измерения": "Unit",
        "Цена": "Price",
        "Цена за единицу": "Price",      
        "Сумма": "Sum",
        "Сумма с НДС": "Sum",
        "Сумма НДС": "VAT"
    }
    
    closest_match = process.extractOne(header, cell_types.keys())
    
    if closest_match:
        return cell_types[closest_match[0]]
    
    return "Unknown"

def create_json_structure(dataset, labels):

    # Стартовая структура данных
    json_data = {
        "docs": []    
    }

    for i in range(len(dataset)):
        title = ''
        number = ''
        date = ''
        bankaccount = ''
        paycode = ''
        id_main = ''
        id_counterparty = ''
        vendor = ''
        customer = ''
        coord_list = []

        coords_dict = {}

        # Добавление элементов
        coords_dict['TYPE'] = []
        coords_dict['DATE'] = []
        coords_dict['NUMBER'] = []
        coords_dict['BANKACCOUNT'] = []
        coords_dict['PAYCODE'] = []
        coords_dict['BIN_IIN'] = []
        coords_dict['BIN_IIN_C'] = []
        coords_dict['VENDOR'] = []
        coords_dict['CUSTOMER'] = []
        coords_dict['ORG'] = []
        coords_dict['STORAGE'] = []
        coords_dict['CONTRACT'] = []
        coords_dict['ACC'] = []
        coords_dict['RESP'] = []

        json_block = {}
        
        file_path = dataset[i]['path']
        json_block['image'] = file_path

        filename_with_ext = os.path.basename(file_path)    
        task_id, _ = os.path.splitext(filename_with_ext)

        json_block['task_id'] = task_id

        json_block['entities'] = []
        json_block['tables'] = {}

        new_entities = {
            "TYPE": {
            "text": '',
            "coords": []
            },
            "NUMBER": {
            "text": '',
            "coords": []
            },
            "DATE": {
            "text": '',
            "coords": []
            },
            "BANKACCOUNT": {
            "text": '',
            "coords": []
            },
            "PAYCODE": {
            "text": '',
            "coords": []
            },
            "BIN_IIN": {
            "text": '',
            "coords": []
            },
            "BIN_IIN_C": {
            "text": '',
            "coords": []
            },
            "VENDOR": {
            "text": '',
            "coords": []
            },
            "CUSTOMER": {
            "text": '',
            "coords": []
            },
            "ORG": {
            "text": '',
            "coords": []
            },
            "STORAGE": {
            "text": '',
            "coords": []
            },
            "CONTRACT": {
            "text": '',
            "coords": []
            },
            "ACC": {
            "text": '',
            "coords": []
            },
            "RESP": {
            "text": '',
            "coords": []
            },
        }
        
        for idx, label in enumerate(labels[i]):        
            if label != 'O':

                if label == 'B-TITLE' or label == 'I-TITLE' or label == 'E-TITLE' or label == 'S-TITLE':
                    title = title + ' ' + dataset[i]['words'][idx]
                    coords_dict['TYPE'].append(dataset[i]['bboxes'][idx])             
                elif label == 'B-NUM' or label == 'I-NUM' or label == 'E-NUM' or label == 'S-NUM':
                    new_entities["NUMBER"]["text"] = new_entities["NUMBER"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['NUMBER'].append(dataset[i]['bboxes'][idx])               
                elif label == 'B-DATE' or label == 'I-DATE' or label == 'E-DATE' or label == 'S-DATE':
                    new_entities["DATE"]["text"] = new_entities["DATE"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['DATE'].append(dataset[i]['bboxes'][idx])             
                elif label == 'S-BANKACCOUNT':
                    new_entities["BANKACCOUNT"]["text"] = new_entities["BANKACCOUNT"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['BANKACCOUNT'].append(dataset[i]['bboxes'][idx]) 
                elif label == 'S-PAYCODE':
                    new_entities["PAYCODE"]["text"] = new_entities["PAYCODE"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['PAYCODE'].append(dataset[i]['bboxes'][idx]) 
                elif label == 'S-ID':
                    new_entities["BIN_IIN"]["text"] = new_entities["BIN_IIN"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['BIN_IIN'].append(dataset[i]['bboxes'][idx]) 
                elif label == 'S-IDCOUNTERPARTY':
                    new_entities["BIN_IIN_C"]["text"] = new_entities["BIN_IIN_C"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['BIN_IIN_C'].append(dataset[i]['bboxes'][idx]) 
                elif label == 'B-VENDOR' or label == 'I-VENDOR' or label == 'E-VENDOR' or label == 'S-VENDOR':
                    new_entities["VENDOR"]["text"] = new_entities["VENDOR"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['VENDOR'].append(dataset[i]['bboxes'][idx]) 
                elif label == 'B-CUSTOMER' or label == 'I-CUSTOMER' or label == 'E-CUSTOMER' or label == 'S-CUSTOMER':
                    new_entities["CUSTOMER"]["text"] = new_entities["CUSTOMER"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['CUSTOMER'].append(dataset[i]['bboxes'][idx]) 
                elif label == 'B-ORG' or label == 'I-ORG' or label == 'E-ORG' or label == 'S-ORG':
                    new_entities["ORG"]["text"] = new_entities["ORG"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['ORG'].append(dataset[i]['bboxes'][idx]) 
                elif label == 'B-STORAGE' or label == 'I-STORAGE' or label == 'E-STORAGE' or label == 'S-STORAGE':
                    new_entities["STORAGE"]["text"] = new_entities["STORAGE"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['STORAGE'].append(dataset[i]['bboxes'][idx]) 
                elif label == 'B-CONTRACT' or label == 'I-CONTRACT' or label == 'E-CONTRACT' or label == 'S-CONTRACT':
                    new_entities["CONTRACT"]["text"] = new_entities["CONTRACT"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['CONTRACT'].append(dataset[i]['bboxes'][idx]) 
                elif label == 'B-ACC' or label == 'I-ACC' or label == 'E-ACC' or label == 'S-ACC':
                    new_entities["ACC"]["text"] = new_entities["ACC"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['ACC'].append(dataset[i]['bboxes'][idx]) 
                elif label == 'B-RESP' or label == 'I-RESP' or label == 'E-RESP' or label == 'S-RESP':
                    new_entities["RESP"]["text"] = new_entities["RESP"]["text"] + ' ' + dataset[i]['words'][idx]
                    coords_dict['RESP'].append(dataset[i]['bboxes'][idx]) 

        new_entities["TYPE"]["text"] = get_document_type(title)
        new_entities["TYPE"]["coords"] = (merge_coordinates(coords_dict['TYPE']) if len(coords_dict['TYPE']) > 0 else [])
        new_entities["NUMBER"]["coords"] = (merge_coordinates(coords_dict['NUMBER']) if len(coords_dict['NUMBER']) > 0 else [])
        new_entities["DATE"]["coords"] = (merge_coordinates(coords_dict['DATE']) if len(coords_dict['DATE']) > 0 else [])
        new_entities["BANKACCOUNT"]["coords"] = (merge_coordinates(coords_dict['BANKACCOUNT']) if len(coords_dict['BANKACCOUNT']) > 0 else [])
        new_entities["PAYCODE"]["coords"] = (merge_coordinates(coords_dict['PAYCODE']) if len(coords_dict['PAYCODE']) > 0 else [])
        new_entities["BIN_IIN"]["coords"] = (merge_coordinates(coords_dict['BIN_IIN']) if len(coords_dict['BIN_IIN']) > 0 else [])
        new_entities["BIN_IIN_C"]["coords"] = (merge_coordinates(coords_dict['BIN_IIN_C']) if len(coords_dict['BIN_IIN_C']) > 0 else [])
        new_entities["VENDOR"]["coords"] = (merge_coordinates(coords_dict['VENDOR']) if len(coords_dict['VENDOR']) > 0 else [])
        new_entities["CUSTOMER"]["coords"] = (merge_coordinates(coords_dict['CUSTOMER']) if len(coords_dict['CUSTOMER']) > 0 else [])
        new_entities["ORG"]["coords"] = (merge_coordinates(coords_dict['ORG']) if len(coords_dict['ORG']) > 0 else [])
        new_entities["STORAGE"]["coords"] = (merge_coordinates(coords_dict['STORAGE']) if len(coords_dict['STORAGE']) > 0 else []) 
        new_entities["CONTRACT"]["coords"] = (merge_coordinates(coords_dict['CONTRACT']) if len(coords_dict['CONTRACT']) > 0 else [])
        new_entities["ACC"]["coords"] = (merge_coordinates(coords_dict['ACC']) if len(coords_dict['ACC']) > 0 else [])
        new_entities["RESP"]["coords"] = (merge_coordinates(coords_dict['RESP']) if len(coords_dict['RESP']) > 0 else [])
        
        for entity, data_item in new_entities.items():
            
            entity_object = {
                "entity": entity,
                "text": data_item["text"].strip(),
                "coords": data_item["coords"]
            }
            
            
            json_block["entities"].append(entity_object)


        if new_entities["TYPE"]["text"] == "Payment":
            ocr_table_json = doc_table_ocr(dataset[i]['path'], new_entities["TYPE"]["text"])
        else:
            ocr_table_json = table_recognition(dataset[i]['path'], new_entities["TYPE"]["text"])

        json_block["tables"] = ocr_table_json['tables']
        json_data['docs'].append(json_block)

    file_path = 'lilt_output.json'
    with open(file_path, 'w', encoding='utf-8') as json_file:
        json.dump(json_data, json_file, ensure_ascii=False, indent=4)

    data_result = {
        "json_data": json_data,
    }

    return data_result