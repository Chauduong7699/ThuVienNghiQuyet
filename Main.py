import os
import threading
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, render_template, request, jsonify, session, send_from_directory
import ollama
import PyPDF2
import numpy as np
import pickle
import re
import unicodedata
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash

DB_USERS = "users.db"

def init_db():
    """Khởi tạo cơ sở dữ liệu lưu tài khoản cán bộ"""
    conn = sqlite3.connect(DB_USERS)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            fullname TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

# Gọi khởi tạo cơ sở dữ liệu
init_db()

import sys # Đảm bảo hệ thống nạp thêm thư viện hệ thống này

# 🔥 ĐOẠN ĐIỀU CHỈNH ĐƯỜNG DẪN ĐẶC BIỆT KHI ĐÓNG GÓI THÀNH FILE .EXE
if getattr(sys, 'frozen', False):
    # Nếu hệ thống đang được kích hoạt từ file .exe đã đóng gói độc lập
    base_dir = sys._MEIPASS
else:
    # Nếu hệ thống đang chạy code thô thông thường trong VS Code
    base_dir = os.path.dirname(os.path.abspath(__file__))

# Ép Flask nạp thư mục templates và static chạy ngầm bên trong file .exe
app = Flask(
    __name__,
    template_folder=os.path.join(base_dir, 'templates'),
    static_folder=os.path.join(base_dir, 'static')
)
app.secret_key = "dang_uy_pqlhv_secret_key_bao_mat" # Giữ nguyên khóa bảo mật session của đồng chí

DATA_FOLDER = "data"
CACHE_FILE = "embeddings_cache.pkl"
EXECUTOR = ThreadPoolExecutor(max_workers=3)

os.makedirs(DATA_FOLDER, exist_ok=True)

# ==========================
# GLOBAL VARIABLES (LOCK PROTECTED)
# ==========================
document_chunks = []
chunk_embeddings = []
chunk_sources = []
document_metadata = {}
EMBEDDING_READY = False
BUILDING = False
db_lock = threading.Lock() # Khóa để tránh xung đột ghi dữ liệu đồng thời

# --- HÀM XỬ LÝ DẤU TIẾNG VIỆT ---
def remove_accents(input_str):
    if not input_str: return ""
    s1 = ''.join(c for c in unicodedata.normalize('NFD', input_str) if unicodedata.category(c) != 'Mn')
    s1 = s1.replace('đ', 'd').replace('Đ', 'D')
    return s1.lower().strip()

# ==========================
# EXTRACT RESOLUTION NAME FROM PDF
# ==========================
def extract_law_name_from_pdf(file_path):
    try:
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            text = ""
            for i in range(min(2, len(reader.pages))):
                page = reader.pages[i]
                text_extracted = page.extract_text()
                if text_extracted:
                    text += text_extracted
        
        match = re.search(r'(Nghị\s+quyết\s+số[\s\w\-\/]+)', text, re.IGNORECASE)
        if match:
            return match.group(1).strip().replace('\n', ' ')
            
        if "Đảng ủy" in text or "Chi bộ" in text:
            for line in text.split('\n'):
                if "NGHỊ QUYẾT" in line.upper():
                    return line.strip()

        return os.path.basename(file_path).replace(".pdf", "").strip()
    except Exception as e:
        print(f"⚠️ Lỗi trích xuất tên Nghị quyết từ {file_path}: {e}")
        return os.path.basename(file_path).replace(".pdf", "").strip()

# ==========================
# CACHE MANAGEMENT (THREAD-SAFE)
# ==========================
def save_cache():
    global document_chunks, chunk_embeddings, chunk_sources
    try:
        with db_lock:
            cache_data = {
                "chunks": document_chunks,
                "embeddings": chunk_embeddings,
                "sources": chunk_sources,
                "metadata": document_metadata
            }
            with open(CACHE_FILE, "wb") as f:
                pickle.dump(cache_data, f)
        print("💾 Đã cập nhật bộ nhớ đệm thành công!")
    except Exception as e:
        print(f"❌ Lỗi khi lưu cache: {e}")

def load_cache():
    global document_chunks, chunk_embeddings, chunk_sources, document_metadata, EMBEDDING_READY
    if not os.path.exists(CACHE_FILE):
        return False
    try:
        with open(CACHE_FILE, "rb") as f:
            data = pickle.load(f)
            if isinstance(data, dict) and "embeddings" in data:
                if len(data["chunks"]) == len(data["embeddings"]):
                    document_chunks = data["chunks"]
                    chunk_embeddings = data["embeddings"]
                    chunk_sources = data["sources"]
                    document_metadata = data.get("metadata", {})
                    EMBEDDING_READY = True
                    return True
        return False
    except Exception as e:
        print(f"❌ Lỗi đọc cache: {e}")
        return False

# ==========================
# LOAD & ASYNC BUILD EMBEDDINGS
# ==========================
def init_system():
    """Chạy bất đồng bộ lúc khởi động hệ thống để tránh treo Flask"""
    global document_metadata
    print("🚀 Hệ thống đang kiểm tra và khởi tạo dữ liệu văn kiện...")
    
    if load_cache():
        print(f"✅ Đã nạp thành công {len(document_chunks)} đoạn vector từ bộ nhớ đệm.")
        # Cập nhật lại metadata cho các file hiện có nếu cache cũ chưa lưu
        files = [f for f in os.listdir(DATA_FOLDER) if f.lower().endswith(".pdf")]
        for file in files:
            if file not in document_metadata:
                path = os.path.join(DATA_FOLDER, file)
                document_metadata[file] = {"law_name": extract_law_name_from_pdf(path), "file_name": file}
        return

    files = [f for f in os.listdir(DATA_FOLDER) if f.lower().endswith(".pdf")]
    if files:
        build_embeddings_async(files)

def build_embeddings_async(files, append_mode=False):
    global BUILDING
    if BUILDING: return
    BUILDING = True
    EXECUTOR.submit(process_embeddings_task, files, append_mode)

def process_embeddings_task(files, append_mode):
    global document_chunks, chunk_embeddings, chunk_sources, document_metadata, EMBEDDING_READY, BUILDING
    try:
        chunks_list = []
        sources_list = []
        embs_list = []
        
        max_chunk_len = 1000
        overlap = 200
        
        for file in files:
            path = os.path.join(DATA_FOLDER, file)
            # Cập nhật metadata tên nghị quyết trước
            if file not in document_metadata:
                document_metadata[file] = {"law_name": extract_law_name_from_pdf(path), "file_name": file}
                
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                file_text = ""
                for page in reader.pages:
                    text_extracted = page.extract_text()
                    if text_extracted:
                        file_text += text_extracted + "\n"
                
                file_text = re.sub(r'\s+', ' ', file_text).strip()
                
                start = 0
                while start < len(file_text):
                    end = start + max_chunk_len
                    chunk = file_text[start:end].strip()
                    
                    if len(chunk) > 30:
                        try:
                            res = ollama.embeddings(model="nomic-embed-text", prompt=chunk)
                            embs_list.append(res["embedding"])
                            chunks_list.append(chunk)
                            sources_list.append(file)
                        except Exception as emb_e:
                            print(f"❌ Lỗi tạo vector tại file {file}: {emb_e}")
                    start += (max_chunk_len - overlap)

        if chunks_list:
            with db_lock:
                if append_mode:
                    document_chunks.extend(chunks_list)
                    chunk_embeddings.extend(embs_list)
                    chunk_sources.extend(sources_list)
                else:
                    document_chunks = chunks_list
                    chunk_embeddings = embs_list
                    chunk_sources = sources_list
            
            save_cache()
            EMBEDDING_READY = True
            print(f"✅ Đồng bộ thành công! Hiện tại hệ thống có {len(document_chunks)} đoạn văn bản.")
    except Exception as e:
        print(f"❌ Lỗi nghiêm trọng khi xử lý hệ thống vector: {e}")
    finally:
        BUILDING = False

# ==========================
# SEARCH ENGINE
# ==========================
def search_in_documents(question, top_k=4):
    if not EMBEDDING_READY or not chunk_embeddings: return []
    
    try:
        # 1. Tạo vector câu hỏi và chuẩn hóa dữ liệu
        q_emb = np.array(ollama.embeddings(model="nomic-embed-text", prompt=question)["embedding"])
        
        with db_lock:
            chunk_embs = np.array(chunk_embeddings)
            current_chunks = list(document_chunks)
            current_sources = list(chunk_sources)
        
        # Tính điểm Ngữ nghĩa (Cosine Similarity) gốc
        semantic_scores = np.dot(chunk_embs, q_emb) / (np.linalg.norm(chunk_embs, axis=1) * np.linalg.norm(q_emb) + 1e-8)
        
        # 2. Trích xuất từ khóa nghiệp vụ chuyên sâu
        stop_words = ["la", "gi", "cho", "biet", "o", "tai", "theo", "cua", "cac", "nhung", "ve", "trong", "duoc", "va"]
        # Tách từ bao gồm cả chữ và số độc lập
        words_raw = re.findall(r'\w+', remove_accents(question))
        keywords = [w for w in words_raw if w not in stop_words and len(w) > 1]
        
        valid_results = []
        for i in range(len(current_chunks)):
            base_score = semantic_scores[i]
            chunk_text_clean = remove_accents(current_chunks[i])
            
            # Khởi tạo điểm thưởng từ khóa chính xác
            keyword_bonus = 0
            
            if keywords:
                for kw in keywords:
                    # Nếu từ khóa xuất hiện nguyên cụm trong đoạn văn bản
                    if kw in chunk_text_clean:
                        # KIỂM TRA ĐẶC BIỆT: Nếu từ khóa là CHỮ SỐ hoặc ký tự La Mã (Ví dụ: 2026, 14, xiv, ngày, tháng)
                        # Thường là mốc thời gian hoặc số hiệu điều khoản -> Thưởng điểm cực nặng
                        if kw.isdigit() or re.match(r'^[ivxlmd]+$', kw) or kw in ["ngay", "thang", "nam"]:
                            keyword_bonus += 0.25  # Khớp một số hiệu/mốc thời gian quan trọng cộng ngay 0.25
                        else:
                            keyword_bonus += 0.08  # Từ ngữ nghiệp vụ thông thường cộng 0.08
                
                # Giới hạn trần điểm thưởng từ khóa tối đa là 0.6 để tránh làm nhiễu điểm Vector ngữ nghĩa
                keyword_bonus = min(keyword_bonus, 0.35)
                base_score += keyword_bonus

            valid_results.append((i, base_score))
        
        # 3. Trích xuất kết quả tối ưu nhất
        results = sorted(valid_results, key=lambda x: x[1], reverse=True)[:top_k]
        
        print(f"\n🔍 [HỆ THỐNG HYBRID] ĐỐI CHIẾU TỪ KHÓA CHUẨN XÁC CHO CÂU HỎI: '{question}'")
        for rank, (idx, score) in enumerate(results):
            print(f" Top {rank+1} | Tổng điểm: {score:.3f} | Nguồn: {current_sources[idx]} | Nội dung: {current_chunks[idx][:100]}...")
            
        return [{"text": current_chunks[idx], "source": current_sources[idx]} for idx, _ in results]
        
    except Exception as e:
        print(f"❌ Lỗi tra soát hệ thống ký tự: {e}")
        return []

# ==========================
# INTERACTION CORE (SESSION BASED)
# ==========================
def ask_ai(question, history):
    # Lấy hẳn top_k=4 hoặc 5 để tăng diện tích phủ bối cảnh cho AI
    search_results = search_in_documents(question, top_k=4)
    
    if search_results:
        context_blocks = []
        for r in search_results:
            law_name = document_metadata.get(r['source'], {}).get("law_name", r['source'])
            context_blocks.append(f" VĂN KIỆN [{law_name}]:\n{r['text']}")
        context = "\n---\n".join(context_blocks)
        
        # Thiết lập Prompt kỷ luật cao, ép buộc AI tuân thủ tài liệu
        system_prompt = f"""Bạn là Trợ lý AI chuyên nghiệp, nghiêm túc của Đảng ủy Phòng Quản lý Học viên. 
Nhiệm vụ duy nhất của bạn là trả lời câu hỏi dựa TRÊN CHÍNH XÁC VÀ CHỈ DỰA VÀO thông tin được cung cấp trong NỘI DUNG NGỮ CẢNH dưới đây.

NỘI DUNG NGỮ CẢNH KHÔNG ĐƯỢC PHÉP VI PHẠM:
{context}

⚠️ NGUYÊN TẮC KỶ LUẬT TUYỆT ĐỐI (NẾU VI PHẠM SẼ BỊ PHẠT):
1. Bạn CHỈ ĐƯỢC PHÉP trích lục và trả lời dựa trên thông tin có sẵn trong "NỘI DUNG NGỮ CẢNH" ở trên.
2. Tuyệt đối KHÔNG ĐƯỢC TỰ Ý SUY LUẬN, không được sử dụng kiến thức bên ngoài, không tự đoán mò hay bịa đặt ngày tháng, mốc thời gian, số liệu nếu trong ngữ cảnh không nói đến.
3. Nếu "NỘI DUNG NGỮ CẢNH" không chứa thông tin để trả lời câu hỏi, bạn BẮT BUỘC phải trả lời nguyên văn câu sau: 'Báo cáo đồng chí, nội dung này không được quy định trong các Nghị quyết, văn kiện hiện có trên hệ thống.' không được thêm bớt từ nào khác.
4. Trả lời rõ ràng, nghiêm túc, đúng phong cách văn bản chính luận của Đảng và hoàn toàn bằng tiếng Việt."""
    else:
        system_prompt = "Báo cáo đồng chí, nội dung này không được quy định trong các Nghị quyết, văn kiện hiện có trên hệ thống."

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history[-4:])  # Giữ ngữ cảnh đối thoại gần nhất
    messages.append({"role": "user", "content": question})

    try:
        response = ollama.chat(
            model="qwen2.5-coder:3b",
            messages=messages,
            options={
                "temperature": 0.0,      # 🔥 ÉP BUỘC VỀ 0.0: Triệt tiêu hoàn toàn tính sáng tạo và tự bịa của AI
                "top_p": 0.1,            # Giới hạn phân phối từ ngữ, chỉ chọn những từ có xác suất cao nhất từ văn bản
                "num_predict": 800,      # Độ dài câu trả lời
                "num_ctx": 8192          # Tăng không gian nhớ của bối cảnh lên hẳn 8k tokens để chứa đủ văn bản
            }
        )
        return response["message"]["content"]
    except Exception as e:
        return f"❌ Lỗi xử lý hệ thống AI: {e}"

# ==========================
# FLASK ROUTES
# ==========================
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        data = request.json
        username = data.get("username", "").strip().lower()
        password = data.get("password", "")
        
        if not username or not password:
            return jsonify({"status": "error", "message": "⚠️ Vui lòng nhập đầy đủ tài khoản và mật khẩu."})
            
        conn = sqlite3.connect(DB_USERS)
        cursor = conn.cursor()
        cursor.execute("SELECT password, fullname FROM users WHERE username = ?", (username,))
        user = cursor.fetchone()
        conn.close()
        
        if user and check_password_hash(user[0], password):
            session["username"] = username
            session["fullname"] = user[1]
            session["chat_history"] = [] # Làm sạch lịch sử phiên khi đăng nhập mới
            return jsonify({"status": "success", "message": "✅ Đăng nhập thành công!"})
        else:
            return jsonify({"status": "error", "message": "❌ Tài khoản hoặc mật khẩu không chính xác."})
            
    return render_template("login.html")

@app.route("/register", methods=["POST"])
def register():
    data = request.json
    username = data.get("username", "").strip().lower()
    password = data.get("password", "")
    fullname = data.get("fullname", "").strip()
    
    if not username or not password or not fullname:
        return jsonify({"status": "error", "message": "⚠️ Vui lòng điền đầy đủ các trường thông tin."})
        
    hashed_password = generate_password_hash(password)
    
    try:
        conn = sqlite3.connect(DB_USERS)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO users (username, password, fullname) VALUES (?, ?, ?)", 
                       (username, hashed_password, fullname))
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "message": "✅ Đăng ký tài khoản thành công! Đồng chí có thể đăng nhập ngay."})
    except sqlite3.IntegrityError:
        return jsonify({"status": "error", "message": "⚠️ Tên tài khoản này đã tồn tại trên hệ thống."})

@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"status": "success"})
@app.route("/")
def index():
    # Khóa bảo mật: Nếu chưa có session đăng nhập, chuyển hướng ngay về trang login
    if "username" not in session:
        return render_template("login.html")
    if "chat_history" not in session:
        session["chat_history"] = []
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    try:
        question = request.json.get("question", "").strip()
        if not question:
            return jsonify({"answer": "⚠️ Vui lòng nhập câu hỏi"})
        if not EMBEDDING_READY and not document_chunks:
            return jsonify({"answer": "⏳ Hệ thống đang nạp và xử lý Vector dữ liệu, vui lòng đợi trong giây lát... 😊"})

        # Lấy lịch sử chat từ Session của user hiện tại
        history = session.get("chat_history", [])
        answer = ask_ai(question, history)
        
        # Cập nhật lại lịch sử vào session
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})
        session["chat_history"] = history[-6:] # Giới hạn 6 câu đối thoại gần nhất
        
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"answer": f"❌ Có lỗi xảy ra: {e}"})

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if not file or not file.filename.endswith(".pdf"):
        return jsonify({"message": "❌ Định dạng không hợp lệ, hệ thống chỉ nhận file PDF."})
    
    file_path = os.path.join(DATA_FOLDER, file.filename)
    if os.path.exists(file_path):
        return jsonify({"message": f"⚠️ Nghị quyết '{file.filename}' đã tồn tại trên hệ thống."})
    
    try:
        file.save(file_path)
        
        # Tải tăng tiến (Append mode): Chỉ quét riêng file mới này, giữ nguyên dữ liệu cũ
        build_embeddings_async([file.filename], append_mode=True)
        
        return jsonify({"message": "✅ Đã nhận file! Hệ thống đang tiến hành phân tích và đồng bộ hóa dữ liệu...", "status": "success"})
    except Exception as e:
        return jsonify({"message": f"❌ Lỗi xử lý file: {e}", "status": "error"})

@app.route("/get_laws", methods=["GET"])
def get_laws():
    with db_lock:
        laws = list(set(meta["law_name"] for meta in document_metadata.values()))
    return jsonify({"laws": laws})

@app.route("/clear_chat", methods=["POST"])
def clear_chat():
    """API bổ sung để xóa lịch sử của riêng user khi bấm Làm Mới"""
    session["chat_history"] = []
    return jsonify({"status": "success"})

@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "embedding_ready": EMBEDDING_READY,
        "building": BUILDING,
        "files_loaded": len(document_metadata)
    })

import webbrowser # Bảo đảm hệ thống nạp thêm công cụ gọi trình duyệt này

if __name__ == "__main__":
    # 1. Khởi tạo luồng quét dữ liệu văn kiện ngầm như cũ
    threading.Thread(target=init_system, daemon=True).start()
    
    # 🔥 TUYỆT CHIÊU: Ép máy tính tự động mở trình duyệt web sau 1.5 giây khi click đúp file .exe
    def open_browser():
        webbrowser.open("http://127.0.0.1:5000")
    threading.Timer(1.5, open_browser).start()
    
    # 2. Kích hoạt Server Flask ở chế độ nền ổn định
    app.run(host="0.0.0.0", port=5000, debug=False)