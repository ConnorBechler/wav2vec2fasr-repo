"""
Basic server for interfacing wav2vec2fasr with other apps
Draws on the following references:
https://medium.com/@faz.pak/run-flask-rest-api-app-with-file-upload-api-its-easier-than-you-think-8620679265c3
https://community.hetzner.com/tutorials/building-a-flask-api-to-transcribe-audio-files-using-whisper-ai
https://stackoverflow.com/questions/26980713/solve-cross-origin-resource-sharing-with-flask
https://copilot.microsoft.com/shares/RRUANj2vQveFhniSJ3m83 - used copilot to help debug NPM axios error on the MiDRF backend
TODO: Maybe add whisper finetuning support
"""


from flask import Flask, jsonify, request, g
from dotenv import dotenv_values
from werkzeug.utils import secure_filename
from werkzeug.security import check_password_hash, generate_password_hash
from hashlib import sha256
from flask_cors import CORS
from importlib import resources as il_resources
import sqlite3
import os
import time

from wav2vec2fasr.forcedalignment import transcribe_audio, load_model_and_processor
from wav2vec2fasr.transcribe import load_whisper_pipeline, whisper_transcribe, load_whisper_model_and_processor, whisper_transcribe_mp
import wav2vec2fasr
from torch.cuda import is_available
from pathlib import Path
with il_resources.path(wav2vec2fasr, "serverfiles") as path:
        file_dir = Path(path)
        upload_dir = file_dir.joinpath("uploads")
        transcript_dir = file_dir.joinpath("transcripts")
#os.makedirs(upload_dir, exist_ok=True)
#os.makedirs(transcript_dir, exist_ok=True)

dotconfig = dotenv_values(file_dir.joinpath(".env"))

def allowedFile(filename):
    return('.' in filename and filename.rsplit('.', 1)[1].lower() in ["mp3","wav","m4a","flac","webm","mp4","oga","ogg"])

def reformat_output(ts_output):
    sentences = [
        {
            'startTime' : sent[0]/1000, 
            'endTime' : sent[1]/1000, 
            'content' : sent[2],
            'metadata' : {
               'confidence' : None,
               'wordCount' : len(sent[2].split(' ')),
               'speaker' : 1,
               'header2' : 'SID'
            }
        } 
            for sent in ts_output['utterances']]
    return(sentences)

if is_available(): device = "cuda"
else: device = "cpu"
asr_type = "whisper"

if asr_type == "wav2vec2":
    model, processor = load_model_and_processor("C:/Users/bechl/code/npp_asr/output/model_2025-07-21_3_fsd/", device=device)
elif asr_type == "whisper":
    model, processor = load_whisper_model_and_processor("openai/whisper-tiny", device=device)
    #model, processor = load_whisper_model_and_processor("C:/Users/bechl/OneDrive - Michigan State University/Research/PennDutch/whisper-pd-small-1/", device=device)
    #pipeline = load_whisper_pipeline("openai/whisper-tiny", device=device)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 3000 * 1024 * 1024  # 3 GB
app.config['CORS_HEADER'] = 'application/json'
CORS(app)

def make_dicts(cursor, row):
    return dict((cursor.description[idx][0], value)
                for idx, value in enumerate(row))

def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(file_dir.joinpath(dotconfig["DB_PATH"]))
        db.row_factory = make_dicts
    return db

def query_db(query, args=(), one=False, commit=False):
    db = get_db()
    cur = db.execute(query, args)
    if commit: db.commit()
    rv = cur.fetchall()
    cur.close()
    return (rv[0] if rv else None) if one else rv

def authenticate_api_key(api_key):
    rows = query_db("select key from machinekeys")
    if len(rows) > 0:
        hits = [r for r in rows if check_password_hash(r["key"], api_key)]
        if len(hits) >= 1: return(True)
    return(False)

def get_name_from_key(key):
    if key == dotconfig["DB_PASSWORD"]:
        return "DB_ADMINISTRATOR"
    else:
        rows = query_db("select * from machinekeys")
        if len(rows) > 0:
            machine = [r["machine"] for r in rows if check_password_hash(r["key"], key)][0]
            return machine
        else: raise Exception("Error: No API Keys present in database")

# Initialize tables if they're not already present
with app.app_context():
    query_db("create table if not exists machinekeys (key varchar, machine char)", commit=True)
    query_db("create table if not exists jobs (id char, machine char, filename char, time char, status char)", commit=True)

@app.before_request
def before_request():
    api_key = request.headers.get('API-Key')
    if not api_key or (not authenticate_api_key(api_key) and api_key!=dotconfig["DB_PASSWORD"]):
        return jsonify({'error': 'Unauthorized'}), 401

@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()

@app.route('/upload', methods=['POST', 'GET'])
def fileUpload():
    if request.method == 'POST':
        api_key = request.headers.get('API-Key')
        print(request)
        file = request.files.getlist('file')
        filename, filepath, output = "", "", ""
        print(request.files, "....")
        for f in file:
            print(f.filename)
            filename = secure_filename(f.filename)
            print(filename)
            if allowedFile(filename):
                machine = get_name_from_key(api_key)
                jtime = time.asctime() #request.headers.get("Date")
                id = sha256(f"{filename+machine+str(time.time())}".encode("utf-8")).hexdigest()
                suffix = Path(filename).suffix
                filepath = file_dir.joinpath(id + suffix)
                f.save(filepath)
                query_db("insert into jobs VALUES(?, ?, ?, ?, ?)",
                         (id, machine, filename, jtime, 'processing'), commit=True)
                try :
                    if asr_type=="wav2vec2":
                        output = transcribe_audio(filepath, model=model, processor=processor,output=None, device=device)
                    elif asr_type=="whisper":
                        output = whisper_transcribe_mp(str(filepath), model=model, processor=processor, language="english", device=device)
                        #output = whisper_transcribe(filepath, pipeline=pipeline, language="english")
                    output = reformat_output(output)
                    os.remove(filepath)
                    query_db("update jobs set status = 'success' where id = ?", [id], commit=True)
                except Exception as e:
                    query_db("update jobs set status = 'failure' where id = ?", [id], commit=True)
                    return jsonify({"name": filename, "status": "failure", "message" : e}), 400
            else:
                return jsonify({"name": filename, "status": "failure", "message" : "file type not allowed"}), 400
        return jsonify({"name": filename, "status": "success", "results" : output})
    else:
        api_key = request.headers.get('API-Key')
        machine = get_name_from_key(api_key)
        jobs = query_db("select * from jobs where machine = ?", [machine])
        return jsonify(jobs)
    
@app.route('/admin/machinekeys', methods=['POST','GET'])
def modKeys():
    api_key = request.headers.get('API-Key') 
    if api_key==dotconfig["DB_PASSWORD"]:
        if request.method == 'POST':
            data = request.form
            if "key" in data and "machine" in data:
                mk = generate_password_hash(data["key"])
                machine = data["machine"]
                query_db("insert into machinekeys VALUES(?, ?)", (mk, machine), commit=True)
                return jsonify({"message": "Successfully added keys to database"})
            elif "delete" in data:
                query_db("delete from machinekeys where machine = ?", [data["delete"]], commit=True)
                return jsonify({"message" : f"Successfully removed machine {data['delete']}'s key"})
            else: return jsonify({'message':'Improper request'}), 400
        elif request.method == 'GET':
            result = query_db("SELECT * FROM machinekeys")
            return result
    else : return jsonify({'message': 'Administrators only'}), 400
    
if __name__ == "__main__":
     app.run(debug=True)
     """Testing Command
     curl -v -X POST http://127.0.0.1:5000/upload -F "file=@C:/Users/bechl/code/npp_asr/wav-eaf-meta/wq14_039.wav;filename=wq14_039.wav"
     curl -v POST http://127.0.0.1:5000/admin/machinekeys -F "mk=KEY" -F "machine=NAME" -H "API-Key: KEY"
     """