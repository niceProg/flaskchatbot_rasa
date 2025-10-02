# Chatbot Project

Proyek ini adalah implementasi chatbot berbasis Python menggunakan Flask dan PyTorch, serta integrasi dengan framework Rasa untuk Natural Language Understanding (NLU) dan dialog management.

## Struktur Folder

- **flask_chatbot/**  
  Chatbot berbasis Flask dan PyTorch.
  - `app.py` : Entry point aplikasi Flask.
  - `chatbot_model.py` : Definisi arsitektur model chatbot.
  - `chatbot_model.pth` : File model hasil training (PyTorch).
  - `intents.json` : Dataset intent dan response chatbot.
  - `nltk_utils.py` : Utility untuk preprocessing teks (tokenisasi, stemming).
  - `requirements.txt` : Daftar dependensi Python.
  - `train.py` : Script untuk training model chatbot.
  - `utils.py` : Fungsi-fungsi pendukung.
  - `chatenv/` : Virtual environment Python.

- **rasa/**  
  Chatbot berbasis Rasa.
  - `config.yml` : Konfigurasi pipeline NLU.
  - `credentials.yml` : Konfigurasi kredensial untuk channel.
  - `domain.yml` : Definisi intent, entities, responses, dan actions.
  - `endpoints.yml` : Konfigurasi endpoint custom actions.
  - `actions/` : Custom actions untuk Rasa.
  - `data/` : Dataset NLU, stories, dan rules.
  - `models/` : Model hasil training Rasa.
  - `tests/` : File testing untuk stories.

## Cara Instalasi

1. **Clone repository**
   ```bash
   git clone <repo-url>
   cd flask_chatbot
   ```

2. **Aktifkan virtual environment**
   ```bash
   source chatenv/bin/activate
   ```

3. **Install dependensi**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi Flask**
   ```bash
   python app.py
   ```

5. **(Opsional) Jalankan Rasa**
   ```bash
   cd ../rasa
   rasa run
   ```

## Cara Training Model

- **Flask Chatbot (PyTorch)**
  ```bash
  python train.py
  ```

- **Rasa**
  ```bash
  rasa train
  ```

## Konfigurasi dan Dataset

- Intent dan response chatbot didefinisikan di `intents.json` (Flask) dan `data/nlu.yml` (Rasa).
- Custom actions dapat ditambahkan di `rasa/actions/actions.py`.

## Fitur

- Chatbot dapat menjawab pertanyaan sesuai intent yang telah didefinisikan.
- Mendukung pengembangan dengan model PyTorch dan framework Rasa.
- Mudah dikembangkan dan diintegrasikan dengan berbagai channel.

## Kontribusi

Silakan buat pull request atau issue untuk perbaikan dan pengembangan fitur.

## Lisensi

Proyek ini menggunakan lisensi MIT.

---

**Catatan:**  
Pastikan Python 3.9 dan pip sudah terinstall di sistem Anda.