import streamlit as st
import os
import zipfile
import tempfile
import json
import datetime
from pathlib import Path
from collections import Counter
import re
import matplotlib.pyplot as plt
import plotly.express as px
from dotenv import load_dotenv
from groq import Groq
import concurrent.futures
import uuid
from faster_whisper import WhisperModel, BatchedInferencePipeline
import torch
import google.generativeai as genai
import traceback
import threading
import time
from streamlit.runtime.scriptrunner import get_script_run_ctx, add_script_run_ctx
import sqlite3
import pandas as pd
from contextlib import contextmanager

# Correção para monkey-patching do tqdm
import tqdm.contrib.concurrent
@contextmanager
def patched_ensure_lock(tqdm_class, lock_name=""):
    old_lock = getattr(tqdm_class, '_lock', None)
    lock = old_lock or tqdm_class.get_lock()
    lock = getattr(lock, lock_name, lock)
    tqdm_class.set_lock(lock)
    try:
        yield lock
    finally:
        if old_lock is None:
            try:
                del tqdm_class._lock
            except AttributeError:
                pass
        else:
            tqdm_class.set_lock(old_lock)

tqdm.contrib.concurrent.ensure_lock = patched_ensure_lock

# Carregar variáveis de ambiente
load_dotenv()

# Configurações iniciais
st.set_page_config(
    page_title="Transcritor e Analisador de Áudio",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Diretórios
PROJECT_DIR = Path(__file__).parent
CACHE_DIR = PROJECT_DIR / 'cache'
DATA_DB_FILE = CACHE_DIR / 'session_data.db'

# Funções de persistência com SQLite
def ensure_cache_directory():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

def init_db():
    ensure_cache_directory()
    conn = sqlite3.connect(DATA_DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS batches
                 (batch_id TEXT PRIMARY KEY, data TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS batch_groups
                 (group_name TEXT PRIMARY KEY, batches TEXT)''')
    conn.commit()
    conn.close()

def save_data_locally():
    init_db()
    conn = sqlite3.connect(DATA_DB_FILE)
    c = conn.cursor()
    # Salvar batches
    for batch_id, batch_data in st.session_state.batches.items():
        data_json = json.dumps(batch_data, ensure_ascii=False)
        c.execute('INSERT OR REPLACE INTO batches (batch_id, data) VALUES (?, ?)', (batch_id, data_json))
    # Remover batches deletados
    existing_ids = set(st.session_state.batches.keys())
    if existing_ids:
        c.execute('DELETE FROM batches WHERE batch_id NOT IN ({})'.format(','.join('?' for _ in existing_ids)), list(existing_ids))
    # Salvar grupos
    for group_name, batch_list in st.session_state.batch_groups.items():
        batches_json = json.dumps(batch_list, ensure_ascii=False)
        c.execute('INSERT OR REPLACE INTO batch_groups (group_name, batches) VALUES (?, ?)', (group_name, batches_json))
    conn.commit()
    conn.close()

def load_data_locally():
    init_db()
    conn = sqlite3.connect(DATA_DB_FILE)
    c = conn.cursor()
    data = {
        'batches': {},
        'processed_batches': set(),
        'batch_groups': {}
    }
    # Carregar batches
    c.execute('SELECT batch_id, data FROM batches')
    for batch_id, data_json in c.fetchall():
        try:
            batch_data = json.loads(data_json)
            data['batches'][batch_id] = batch_data
            data['processed_batches'].add(batch_id)
        except json.JSONDecodeError:
            st.warning(f'Dados corrompidos para batch {batch_id}. Ignorando.')
    # Carregar grupos
    c.execute('SELECT group_name, batches FROM batch_groups')
    for group_name, batches_json in c.fetchall():
        try:
            batch_list = json.loads(batches_json)
            data['batch_groups'][group_name] = batch_list
        except json.JSONDecodeError:
            st.warning(f'Dados corrompidos para grupo {group_name}. Ignorando.')
    conn.close()
    return data

def add_processed_batch(batch_id, batch_data):
    st.session_state.batches[batch_id] = batch_data
    st.session_state.processed_batches.add(batch_id)
    save_data_locally()

def init_session_state():
    if 'initialized' not in st.session_state:
        data = load_data_locally()
        st.session_state.batches = data.get('batches', {})
        st.session_state.processed_batches = data.get('processed_batches', set())
        st.session_state.batch_groups = data.get('batch_groups', {})
        st.session_state.initialized = True

# Carregamento global do modelo Whisper
@st.cache_resource
def load_whisper_model():
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel("distil-large-v3", device=device, compute_type=compute_type)
    return model

WHISPER_MODEL = load_whisper_model()

# Função transcribe_audio corrigida
def transcribe_audio(file_path):
    try:
        segments, info = WHISPER_MODEL.transcribe(str(file_path), beam_size=5, language="pt")
        transcription = ' '.join([seg.text for seg in segments])
        duration = info.duration
        return transcription.strip(), None, duration
    except Exception as e:
        return "", f"Erro na transcrição: {str(e)}", 0

# Função de análise de KPIs para cobrança
def collection_kpis(texts, durations):
    total_calls = len(texts)
    agreements = sum(1 for text in texts if re.search(r'\b(acordo|pagamento|recuperad[oa])\b', text.lower()))
    abandoned = sum(1 for text, dur in zip(texts, durations) if dur < 15 or len(text.split()) < 15 or re.search(r'\b(desligou|caiu|muda|encerrada|abandonad[oa])\b', text.lower()))
    success_rate = (agreements / total_calls * 100) if total_calls > 0 else 0
    avg_length = sum(len(text.split()) for text in texts) / total_calls if total_calls > 0 else 0
    return {
        'total_calls': total_calls,
        'agreements_closed': agreements,
        'abandoned_calls': abandoned,
        'success_rate': round(success_rate, 2),
        'avg_call_length_words': round(avg_length, 2)
    }

@st.cache_data(show_spinner=False)
def analyze_with_ai(text, analysis_type='quantitative'):
    groq_key = os.getenv('GROQ_API_KEY')
    gemini_key = os.getenv('GEMINI_API_KEY')
    
    if not groq_key:
        return "⚠️ Chave Groq não configurada."
    
    client = Groq(api_key=groq_key)
    
    if analysis_type == 'quantitative':
        prompt = f"Forneça uma análise quantitativa detalhada e precisa para chamadas de cobrança, focando em KPIs como número de acordos fechados, chamadas abandonadas, taxa de sucesso, duração média das chamadas, e outras métricas mensuráveis. Inclua números calculados, explicações e sugestões de melhoria baseadas no texto completo fornecido. Texto: {text}"
    else:
        prompt = f"Realize uma análise qualitativa profunda e fiel para chamadas de cobrança, cobrindo sentimento do cliente, motivos comuns de inadimplência, clusters de personas de devedores (perfil de persona), aging de dívida, faixas etárias, estados/regiões, temas recorrentes, tom das conversas, e todos os insights qualitativos possíveis extraídos dos áudios. Forneça exemplos do texto e recomendações acionáveis. Texto: {text}"
    
    groq_result = ""
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="mixtral-8x7b-32768",
            )
            groq_result = response.choices[0].message.content
            break
        except Exception as e:
            if attempt == 2:
                groq_result = f"Erro Groq após retries: {str(e)} - Verifique a conexão ou chaves."
            time.sleep(2)
            
    gemini_result = ""
    if gemini_key:
        genai.configure(api_key=gemini_key)
        model = genai.GenerativeModel('gemini-pro')
        gemini_prompt = f"Estruture esta análise qualitativa em um formato de canvas bonito e organizado (usando markdown com seções, tabelas e listas para visualização estruturada), complementando com insights adicionais sobre sentimento do cliente, clusters de persona, aging de dívida, idade, estado e aspectos qualitativos relevantes, garantindo fidelidade ao texto: {groq_result}. Texto original: {text}"
        for attempt in range(3):
            try:
                gemini_response = model.generate_content(gemini_prompt)
                gemini_result = gemini_response.text
                break
            except Exception as e:
                if attempt == 2:
                    gemini_result = f"Erro Gemini após retries: {str(e)} - Verifique a conexão ou chaves."
                time.sleep(2)
    else:
        gemini_result = "⚠️ Chave Gemini não configurada. Adicione GEMINI_API_KEY no .env."
        
    return f"**Análise Groq:**\n{groq_result}\n\n**Complemento Gemini:**\n{gemini_result}"

# Função principal
def main():
    init_session_state()
    ensure_cache_directory()
    
    # Estilos
    st.markdown("""
    <style>
        .main {background-color: #f0f2f6;}
        .stButton>button {background-color: #4CAF50; color: white; border-radius: 8px;}
        .stAlert {background-color: #FFCCCB;}
    </style>
    """, unsafe_allow_html=True)
    
    st.title("🎵 Transcritor e Analisador de Áudio")
    st.markdown("---")

    with st.sidebar:
        st.header("⚙️ Configurações")
        st.subheader("📊 Status do Cache")
        st.write(f"Batches processados: {len(st.session_state.processed_batches)}")
        st.write(f"Total de áudios: {sum(len(batch['files']) for batch in st.session_state.batches.values())}")
        
        if st.session_state.processed_batches:
            st.subheader("📂 Batches Processados")
            for batch_id in list(st.session_state.processed_batches):
                col1, col2 = st.columns([3,1])
                col1.write(f"📦 {batch_id}")
                if col2.button("❌", key=f"remove_{batch_id}"):
                    with st.spinner(f"Removendo {batch_id}..."):
                        if batch_id in st.session_state.batches:
                            del st.session_state.batches[batch_id]
                        st.session_state.processed_batches.discard(batch_id)
                        save_data_locally()
                        time.sleep(0.5)
                    st.rerun()

        if st.button("🗑️ Limpar Todos os Dados", type="secondary"):
            st.session_state.batches = {}
            st.session_state.processed_batches = set()
            st.session_state.batch_groups = {}
            init_db()
            conn = sqlite3.connect(DATA_DB_FILE)
            c = conn.cursor()
            c.execute('DELETE FROM batches')
            c.execute('DELETE FROM batch_groups')
            conn.commit()
            conn.close()
            time.sleep(0.5)
            st.success("✅ Todos os dados foram limpos!")
            st.rerun()
            
        st.subheader("Grupos de Batches")
        new_group_name = st.text_input("Nome do Novo Grupo")
        if st.button("Criar Grupo") and new_group_name:
            if new_group_name not in st.session_state.batch_groups:
                st.session_state.batch_groups[new_group_name] = []
                save_data_locally()
                st.success(f"Grupo {new_group_name} criado!")
                st.rerun()
        for group_name, batch_list in st.session_state.batch_groups.items():
            with st.expander(f"Grupo: {group_name}"):
                st.write(f"Batches: {', '.join(batch_list) if batch_list else 'Nenhum'}")
                add_batch = st.selectbox("Adicionar Batch", [''] + list(st.session_state.batches.keys()), key=f"add_{group_name}")
                if st.button("Adicionar", key=f"btn_add_{group_name}") and add_batch:
                    if add_batch not in batch_list:
                        batch_list.append(add_batch)
                        save_data_locally()
                        st.rerun()

    tab1, tab2, tab3, tab4 = st.tabs(["📤 Upload", "📊 Análise Quantitativa", "🔍 Análise Qualitativa", "📚 Documentação"])

    with tab1:
        st.header("📤 Upload de Arquivos de Áudio")
        uploaded_files = st.file_uploader(
            "Arraste e solte MP3 ou ZIP aqui",
            type=['mp3', 'zip'],
            accept_multiple_files=True,
            help="Suporte para múltiplos MP3 ou um ZIP contendo MP3s"
        )
        if uploaded_files:
            st.write(f"📥 {len(uploaded_files)} arquivo(s) selecionado(s)")
            if st.button("🚀 Processar Arquivos", type="primary"):
                with tempfile.TemporaryDirectory() as temp_dir:
                    temp_dir_path = Path(temp_dir)
                    for uploaded_file in uploaded_files:
                        batch_id = f"{uploaded_file.name}_{uuid.uuid4().hex[:8]}" if uploaded_file.name.lower().endswith('.zip') else uploaded_file.name
                        files_to_process = []
                        
                        if uploaded_file.name.lower().endswith('.zip'):
                            zip_path = temp_dir_path / uploaded_file.name
                            with open(zip_path, 'wb') as f:
                                f.write(uploaded_file.getvalue())
                            try:
                                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                                    zip_ref.extractall(temp_dir)
                                    files_to_process = [file for file in temp_dir_path.rglob('*.mp3')]
                            except zipfile.BadZipFile as e:
                                st.error(f"ZIP inválido {uploaded_file.name}: {str(e)}")
                                continue
                        else:
                            file_path = temp_dir_path / uploaded_file.name
                            with open(file_path, 'wb') as f:
                                f.write(uploaded_file.getvalue())
                            files_to_process.append(file_path)

                        if not files_to_process:
                            st.warning(f"⚠️ Nenhum MP3 válido encontrado no {uploaded_file.name}")
                            continue

                        status_text = st.empty()
                        progress_bar = st.progress(0)
                        batch_transcriptions = {}
                        batch_metadata = {}
                        batch_durations = {}
                        errors = []
                        start_time = time.time()
                        
                        device = "cuda" if torch.cuda.is_available() else "cpu"
                        max_workers = max(1, os.cpu_count() * 4 if device == "cuda" else os.cpu_count() * 2)
                        
                        ctx = get_script_run_ctx()
                        
                        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                            def wrapped_transcribe(file_path):
                                add_script_run_ctx(threading.current_thread(), ctx)
                                return transcribe_audio(file_path)
                            
                            future_to_file = {executor.submit(wrapped_transcribe, file_path): file_path for file_path in files_to_process}
                            
                            for i, future in enumerate(concurrent.futures.as_completed(future_to_file)):
                                file_path = future_to_file[future]
                                filename = file_path.name
                                status_text.text(f"🔄 Processando {filename} ({i+1}/{len(files_to_process)})")
                                try:
                                    transcription, error, duration = future.result()
                                    if transcription:
                                        batch_transcriptions[filename] = transcription
                                        batch_metadata[filename] = {'processed_at': datetime.datetime.now().isoformat(), 'word_count': len(transcription.split()), 'duration': duration}
                                        batch_durations[filename] = duration
                                    else:
                                        errors.append(f"{filename}: {error}")
                                except Exception as e:
                                    errors.append(f"{filename}: Erro inesperado - {str(e)}")
                                    st.error(f"Erro ao processar {filename}: {str(e)}")
                                progress_bar.progress((i + 1) / len(files_to_process))
                        
                        if batch_transcriptions:
                            end_time = time.time()
                            total_time = end_time - start_time
                            batch_data = {
                                'files': list(batch_transcriptions.keys()),
                                'transcriptions': batch_transcriptions,
                                'metadata': batch_metadata,
                                'durations': batch_durations,
                                'created_at': datetime.datetime.now().isoformat(),
                                'processing_time': total_time
                            }
                            add_processed_batch(batch_id, batch_data)
                            st.success(f"✅ Batch {batch_id} processado com {len(batch_transcriptions)} áudios em {total_time:.2f} segundos!")
                            st.balloons()
                            if errors:
                                st.warning("⚠️ Erros em alguns arquivos:\n" + '\n'.join(errors))
                        
                        # Preview das transcrições
                        if batch_id in st.session_state.batches:
                            with st.expander(f"📄 Preview das Transcrições de {batch_id} ({len(st.session_state.batches[batch_id]['files'])} áudios)"):
                                for filename, text in st.session_state.batches[batch_id]['transcriptions'].items():
                                    st.text_area(f"{filename}:", text, height=100, key=f"preview_{batch_id}_{filename}")
                                    
    with tab2:
        st.header("📊 Análise Quantitativa")
        if not st.session_state.processed_batches:
            st.info("Nenhum batch processado. Por favor, faça o upload e processe arquivos na aba 'Upload'.")
        else:
            selected_batch_or_group = st.selectbox(
                "Selecione um Batch ou Grupo para Análise",
                [''] + list(st.session_state.batches.keys()) + list(st.session_state.batch_groups.keys())
            )
            if selected_batch_or_group:
                texts_to_analyze = []
                durations_to_analyze = []
                if selected_batch_or_group in st.session_state.batches:
                    batch_data = st.session_state.batches[selected_batch_or_group]
                    texts_to_analyze = list(batch_data['transcriptions'].values())
                    durations_to_analyze = list(batch_data['durations'].values())
                elif selected_batch_or_group in st.session_state.batch_groups:
                    for batch_id in st.session_state.batch_groups[selected_batch_or_group]:
                        if batch_id in st.session_state.batches:
                            batch_data = st.session_state.batches[batch_id]
                            texts_to_analyze.extend(list(batch_data['transcriptions'].values()))
                            durations_to_analyze.extend(list(batch_data['durations'].values()))
                
                if texts_to_analyze:
                    st.subheader(f"Análise de: {selected_batch_or_group}")
                    kpis = collection_kpis(texts_to_analyze, durations_to_analyze)
                    st.json(kpis)

                    st.subheader("Visualização dos KPIs")
                    df_kpis = pd.DataFrame(kpis.items(), columns=['Métrica', 'Valor'])
                    fig = px.bar(df_kpis, x='Métrica', y='Valor', color='Métrica', title='KPIs de Chamadas de Cobrança')
                    st.plotly_chart(fig, use_container_width=True)

                    st.subheader("Análise Detalhada (IA)")
                    full_text = ' '.join(texts_to_analyze)
                    with st.spinner("Gerando análise quantitativa com IA..."):
                        ai_result = analyze_with_ai(full_text, analysis_type='quantitative')
                        st.markdown(ai_result)
    
    with tab3:
        st.header("🔍 Análise Qualitativa")
        if not st.session_state.processed_batches:
            st.info("Nenhum batch processado. Por favor, faça o upload e processe arquivos na aba 'Upload'.")
        else:
            selected_batch_or_group = st.selectbox(
                "Selecione um Batch ou Grupo para Análise",
                [''] + list(st.session_state.batches.keys()) + list(st.session_state.batch_groups.keys()),
                key='qualitative_select'
            )
            if selected_batch_or_group:
                texts_to_analyze = []
                if selected_batch_or_group in st.session_state.batches:
                    texts_to_analyze = list(st.session_state.batches[selected_batch_or_group]['transcriptions'].values())
                elif selected_batch_or_group in st.session_state.batch_groups:
                    for batch_id in st.session_state.batch_groups[selected_batch_or_group]:
                        if batch_id in st.session_state.batches:
                            texts_to_analyze.extend(list(st.session_state.batches[batch_id]['transcriptions'].values()))
                
                if texts_to_analyze:
                    st.subheader(f"Análise de: {selected_batch_or_group}")
                    full_text = ' '.join(texts_to_analyze)
                    with st.spinner("Gerando análise qualitativa com IA..."):
                        ai_result = analyze_with_ai(full_text, analysis_type='qualitative')
                        st.markdown(ai_result)

    with tab4:
        st.header("📚 Documentação e Informações Técnicas")
        st.markdown("""
        ### Sobre a Aplicação
        Esta aplicação utiliza **Streamlit** para a interface, **Faster Whisper** para a transcrição eficiente de áudios e **Groq/Gemini API** para análises de inteligência artificial.

        ### Estrutura do Projeto
        - **`app.py`**: O arquivo principal da aplicação.
        - **`.env`**: Arquivo para armazenar suas chaves de API (e.g., `GROQ_API_KEY`, `GEMINI_API_KEY`). **Nunca** exponha suas chaves diretamente no código-fonte.
        - **`requirements.txt`**: Lista de dependências Python.
        - **`cache/`**: Diretório para armazenamento local dos dados de sessão e transcrições via **SQLite**, garantindo que as informações persistam mesmo após o reinício da aplicação.

        ### Como Rodar
        1. Crie um ambiente virtual e instale as dependências:
           ```bash
           python -m venv venv
           source venv/bin/activate  # No Windows, use `venv\Scripts\activate`
           pip install -r requirements.txt
           ```
        2. Configure suas chaves de API no arquivo `.env`.
        3. Execute a aplicação:
           ```bash
           streamlit run app.py
           ```
        """)

if __name__ == "__main__":
    main()

