from PIL import Image
import os
import torch.nn.functional as F  # Для применения softmax
import pickle
from flask import Flask, request, jsonify, Response
import json
import zipfile
import io
import glob

from procedures.entity_recognition import (
    prepare_dataset,
    prepare_dataloader,
    run_inference
)

from procedures.create_json import create_json_structure

# Путь к файлу .pkl
pkl_model_path = "./model/model.pkl"

# Загрузка модели
with open(pkl_model_path, 'rb') as f:
    model = pickle.load(f)

app = Flask(__name__)

# Папка c изображениями
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Разрешённые расширения файлов
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_image(image_data, filename):
    img = Image.open(io.BytesIO(image_data))
    result_path = os.path.join(UPLOAD_FOLDER, f'{filename}')
    img.save(result_path)
    return result_path

@app.route('/upload', methods=['POST'])
def upload_file():
    # Проверка наличия файла в теле запроса
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files.get('file')

    # Проверка имени файла
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file.filename.endswith('.zip'):

        try:
            zip_path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(zip_path)
            
            extracted_files = []
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                #Обработка файлов в архиве
                for file_name in zip_ref.namelist():
                    # Проверка, является ли файл изображением
                    if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
                        with zip_ref.open(file_name) as img_file:
                            img_data = img_file.read()
                            # Обработка изображения
                            resized_path = process_image(img_data, file_name)
                            extracted_files.append(resized_path)
        except Exception as e:
            return jsonify({"error": f"Error processing zip: {str(e)}"}), 500

    else:
        # Это обычный файл изображения
        try:
            if file and allowed_file(file.filename):
                img_data = file.read()
                resized_path = process_image(img_data, file.filename)
            else:
                return jsonify({'error': 'File type not allowed'}), 400
        except Exception as e:
            return jsonify({"error": f"Error processing image: {str(e)}"}), 500
    
    # Подготовка данных
    dataset = prepare_dataset()
    # Загрузка данных
    dataloader = prepare_dataloader(dataset)
    # Запуск модели
    predictions = run_inference(dataloader, model=model)
    # Формирование JSON-структуры из предсказанных сущностей
    labels = [[model.config.id2label[p] for p in pred] for pred in predictions]
    response_result = create_json_structure(dataset, labels)

    json_data = response_result["json_data"]

    patterns = ['*.zip', '*.png']

    for pattern in patterns:
        files = glob.glob(os.path.join(UPLOAD_FOLDER, pattern))
        for file in files:
            try:
                os.remove(file)
            except Exception as e:
                print(f'Error deleting file {file}: {e}')

    return jsonify({'message': 'File successfully uploaded', 'result': json_data}), 200

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)



