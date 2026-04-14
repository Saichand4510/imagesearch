from fastapi import FastAPI, UploadFile, File
import shutil
import os
from search import search_similar
from fastapi import Form
app = FastAPI()

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# @app.post("/search")
# async def search(file: UploadFile = File(...)):
#     file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    
#     with open(file_path, "wb") as buffer:
#         shutil.copyfileobj(file.file, buffer)
    
#     results = search_similar(file_path)
    
#     return {
#         "results": [
#             {"image": path, "score": float(score)}
#             for path, score in results
#         ]
#     }



@app.post("/search")
async def search(
    file: UploadFile = File(...),
    query: str = Form(None)
):
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    results = search_similar(file_path, query)
    
    return {
        "results": [
            {"image": path, "score": float(score)}
            for path, score in results
        ]
    }