from img2table.ocr import TesseractOCR
from img2table.document import Image
from fuzzywuzzy import process, fuzz
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pytesseract
import json

def get_cell_type(header):
    # Словарь с типами документов и их заголовками
    cell_types = {
        "наименование": "Item",
        "номенклатура": "Item",
        "характеристика": "Item",
        "код": "ItemId",
        "номенклатурный номер": "ItemId", 
        "кол-во": "Quantity",
        "количество": "Quantity",
        "подлежит отпуску": "Quantity",
        "отпущено": "Quantity", 
        "ед": "Unit",
        "ед.": "Unit",
        "единица измерения": "Unit",
        "цена": "Price",
        "цена за единицу": "Price", 
        "цена за единицу, в": "Price",     
        "сумма": "Sum",
        "сумма с ндс": "Sum",
        "сумма ндс": "VAT",
        "№": "RowNum",
        "номер по порядку": "RowNum"
    }
    
    closest_match = process.extractOne(header, cell_types.keys(), scorer=fuzz.ratio, score_cutoff=90)
    
    if closest_match:
        return cell_types[closest_match[0]]
    
    return "Unknown"

def doc_table_ocr(src, doc_type):

    doc = Image(src)

    psm_doc = 11
    if doc_type == "ReceiptOrder":
        psm_doc = 12
    
    ocr = TesseractOCR(n_threads=1, lang="rus+eng", psm=psm_doc)

    extracted_tables = doc.extract_tables(ocr=ocr,
                                          implicit_rows=False,
                                          implicit_columns=False,
                                          borderless_tables=False,
                                          min_confidence=20)

    if len(extracted_tables) > 0 :
    
        json_table = {}
        
        json_table["tables"] = {}
        
        i = 0
        
        extracted_table = extracted_tables[-1]
        json_table["tables"]["table_" + str(i)] = []
        
        j = 0;
        for key in extracted_table.content:
        
            if key == 0 and doc_type != "Payment":
                current_cell = extracted_table.content[key][0]
                current_coords = [current_cell.bbox.x1, current_cell.bbox.y1, current_cell.bbox.x2, current_cell.bbox.y2]
                next_cell = extracted_table.content[key + 1][0]
                next_coords = [next_cell.bbox.x1, next_cell.bbox.y1, next_cell.bbox.x2, next_cell.bbox.y2]
                if current_coords == next_coords:
                    continue;
            
            table_content = {"row": key, "cells": []}
            json_table["tables"]["table_" + str(i)].append(table_content)

            for cell_table in extracted_table.content[key]:
            
                if (key == 0 and doc_type == "Payment") or (key == 1 and doc_type != "Payment"):
                    processed_text = cell_table.value if cell_table.value is not None else ""
                    processed_text = processed_text.replace("\n", " ") 
                    processed_text = get_cell_type(processed_text.lower())
                else:    
                    processed_text = cell_table.value if cell_table.value is not None else ""
                    processed_text = processed_text.replace("\n", " ") 
        
                current_coords = [cell_table.bbox.x1, cell_table.bbox.y1, cell_table.bbox.x2, cell_table.bbox.y2]
                cells_content = {"text": processed_text,
                                 "coords": current_coords}
                
                json_table["tables"]["table_" + str(i)][j]["cells"].append(cells_content)

            j += 1
        i += 1            
    return json_table

def sort_contours(boxes):
    rows = []
    current_row = []
    boxes = sorted(boxes, key=lambda b: b[1])
    row_tolerance = 10
    for box in boxes:
        if not current_row:
            current_row.append(box)
            continue
        if abs(box[1] - current_row[-1][1]) <= row_tolerance:
            current_row.append(box)
        else:
            rows.append(sorted(current_row, key=lambda b: b[0]))
            current_row = [box]
    rows.append(sorted(current_row, key=lambda b: b[0]))
    return rows

def crop_img(src):
    
    image_path = src
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )

    scale = 20
    hori_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (binary.shape[1] // scale, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, binary.shape[0] // scale))

    horizontal = cv2.erode(binary, hori_kernel, iterations=2)
    horizontal = cv2.dilate(horizontal, hori_kernel, iterations=2)

    vertical = cv2.erode(binary, vert_kernel, iterations=2)
    vertical = cv2.dilate(vertical, vert_kernel, iterations=2)

    mask = cv2.add(horizontal, vertical)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = 5000 
    table_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]

    if not table_contours:
        raise Exception("Tables not detected.")

    largest = max(table_contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    cropped = img[y:y+h, x:x+w]

    return cropped

def table_recognition(src, doc_type):

    img = crop_img(src)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)

    kernel_len = np.array(img).shape[1] // 80
    ver_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_len))
    hor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))

    img_bin = cv2.erode(thresh, kernel, iterations=1)
    img_bin = cv2.dilate(img_bin, kernel, iterations=1)

    vertical_lines = cv2.erode(img_bin, ver_kernel, iterations=3)
    vertical_lines = cv2.dilate(vertical_lines, ver_kernel, iterations=3)

    horizontal_lines = cv2.erode(img_bin, hor_kernel, iterations=3)
    horizontal_lines = cv2.dilate(horizontal_lines, hor_kernel, iterations=3)

    table_mask = cv2.addWeighted(vertical_lines, 0.5, horizontal_lines, 0.5, 0.0)
    table_mask = cv2.erode(~table_mask, kernel, iterations=2)
    _, table_mask = cv2.threshold(table_mask, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(table_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 1000]

    sorted_rows = sort_contours(boxes)

    json_table = {}
    
    json_table["tables"] = {}
    
    json_table["tables"]["table_0"] = []
 
    min_confidence = 30 

    first_cell_list = []

    first_cell_list.append({
    "text": "Item",
    "coords": []
    })

    if doc_type == "InventoryRelease" or doc_type == "ReceiptOrder":
        first_cell_list.append({
        "text": "ItemId",
        "coords": []
        })

    first_cell_list.append({
    "text": "Unit",
    "coords": []
    })

    first_cell_list.append({
    "text": "Quantity",
    "coords": []
    })

    if doc_type == "InventoryRelease" or doc_type == "ReceiptOrder":
        first_cell_list.append({
        "text": "Quantity",
        "coords": []
        })

    first_cell_list.append({
    "text": "Price",
    "coords": []
    })
    
    first_cell_list.append({
    "text": "Sum",
    "coords": []
    })

    if doc_type == "InventoryRelease":

        first_cell_list.append({
        "text": "VAT",
        "coords": []
        })

    first_content = {"row": -1, "cells": first_cell_list}
    json_table["tables"]["table_0"].append(first_content)

    skip_first = 3
    skip_last = 1
    rows_to_process = sorted_rows[skip_first: len(sorted_rows)-skip_last]

    for row_idx, row in enumerate(rows_to_process):

        table_content = {"row": row_idx, "cells": []}
        json_table["tables"]["table_0"].append(table_content)

        for i, box in enumerate(row):
            if doc_type == "InventoryRelease" and i == 0: 
                continue
            elif doc_type == "ReceiptOrder" and (i == 4 or i == 6 or i == 9 or i == 10):
                continue
            elif doc_type == "WorkComplete" and (i == 0 or i == 2 or i == 3):
                continue
            x, y, w, h = box

            if doc_type == "ReceiptOrder":
                pad_top = 1
                pad_bottom = 1
                pad_left = 1
                pad_right = 1
            elif doc_type == "InventoryRelease":
                pad_top = 2
                pad_bottom = 3
                pad_left = 4
                pad_right = 6
            elif doc_type == "WorkComplete":
                pad_top = 0
                pad_bottom = 0
                pad_left = 3
                pad_right = 5

            img_height, img_width = img.shape[:2]
            y1 = max(0, y - pad_top)
            y2 = min(img_height, y + h + pad_bottom)
            x1 = max(0, x - pad_left)
            x2 = min(img_width, x + w + pad_right)

            cell = img[y1:y2, x1:x2]
            cell_gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)

            data = pytesseract.image_to_data(cell_gray, config='--psm 6', lang='rus', output_type=pytesseract.Output.DICT)
            text_parts = []
            for i in range(len(data['text'])):
                if int(data['conf'][i]) >= min_confidence and data['text'][i].strip():
                    cleaned = data['text'][i].replace("|", "").replace("]", "")
                    text_parts.append(cleaned)
            text = " ".join(text_parts).strip()

            cells_content = {
                "text": text,
                "coords": [x, y, x + w, y + h]}

            json_table["tables"]["table_0"][row_idx+1]["cells"].append(cells_content)

    return json_table








