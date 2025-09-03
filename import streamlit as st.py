import streamlit as st
import whisper
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from groq import Groq
import zipfile
import os
import tempfile
from io import BytesIO
import json
from datetime import datetime
from streamlit_option_menu import option_menu
import nltk
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter
import textstat
from langdetect import detect
import re
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore')

# Carregar variáveis de ambiente
load_dotenv()

# Configuração da página
st.set_page_config(
    page_title="🎙️ Ferramenta de Transcrição e Análise",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS customizado para design moderno
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }
    
    .analysis-card {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border-left: 5px solid #FF6B6B;
        margin: 1rem 0;
    }
    
    .upload-section {
        border: 2px dashed #FF6B6B;
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
        background: linear-gradient(135deg, #fff5f5 0%, #ffe0e0 100%);
        margin: 1rem 0;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
        background-color: #f0f2f6;
        border-radius: 10px 10px 0 0;
        color: #262730;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #FF6B6B;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

class AudioTranscriptionAnalyzer:
    def __init__(self):
        self.groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))
        self.whisper_model = None
        
    @st.cache_resource
    def load_whisper_model(_self):
        """Carrega o modelo Whisper com cache"""
        try:
            return whisper.load_model("base")
        except Exception as e:
            st.error(f"Erro ao carregar modelo Whisper: {e}")
            return None
    
    def transcribe_audio(self, audio_file):
        """Transcreve um arquivo de áudio usando Whisper"""
        if self.whisper_model is None:
            self.whisper_model = self.load_whisper_model()
        
        if self.whisper_model is None:
            return "Erro: Não foi possível carregar o modelo Whisper"
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
            tmp_file.write(audio_file.read())
            tmp_file_path = tmp_file.name
        
        try:
            result = self.whisper_model.transcribe(tmp_file_path)
            return result["text"]
        except Exception as e:
            return f"Erro na transcrição: {str(e)}"
        finally:
            if os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)
    
    def extract_zip_and_transcribe(self, zip_file):
        """Extrai arquivos MP3 de um ZIP e transcreve todos"""
        transcriptions = []
        
        try:
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                for file_name in zip_ref.namelist():
                    if file_name.lower().endswith('.mp3'):
                        with zip_ref.open(file_name) as audio_file:
                            audio_content = BytesIO(audio_file.read())
                            transcription = self.transcribe_audio(audio_content)
                            transcriptions.append({
                                'arquivo': file_name,
                                'transcricao': transcription,
                                'timestamp': datetime.now()
                            })
        except Exception as e:
            st.error(f"Erro ao processar ZIP: {e}")
        
        return transcriptions
    
    def analyze_with_groq(self, text, analysis_type="qualitative"):
        """Analisa o texto usando Groq API"""
        if analysis_type == "qualitative":
            prompt = f"""
            Analise o seguinte texto de forma qualitativa e detalhada:
            
            {text[:4000]}  # Limitar tamanho do texto
            
            Forneça uma análise abrangente incluindo:
            1. Temas principais identificados
            2. Sentimentos e emoções predominantes
            3. Insights comportamentais
            4. Padrões de comunicação
            5. Recomendações estratégicas
            6. Pontos de atenção
            
            Seja analítico, objetivo e forneça insights acionáveis.
            """
        else:  # quantitative
            prompt = f"""
            Analise o seguinte texto de forma quantitativa:
            
            {text[:4000]}  # Limitar tamanho do texto
            
            Forneça métricas e dados numéricos incluindo:
            1. Contagem de palavras-chave importantes
            2. Frequência de temas específicos
            3. Análise de sentimento (percentuais)
            4. Métricas de legibilidade
            5. Estatísticas de engajamento
            6. Dados demográficos inferidos
            
            Apresente os resultados em formato estruturado com números e percentuais.
            """
        
        try:
            response = self.groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "Você é um analista de dados sênior especializado em análise de texto e comunicação."},
                    {"role": "user", "content": prompt}
                ],
                model="mixtral-8x7b-32768",
                temperature=0.3,
                max_tokens=2000
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Erro na análise: {str(e)}"

def main():
    # Header principal
    st.markdown('<h1 class="main-header">🎙️ Ferramenta de Transcrição e Análise de Áudio</h1>', unsafe_allow_html=True)
    
    # Inicializar o analisador
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = AudioTranscriptionAnalyzer()
    
    if 'transcriptions' not in st.session_state:
        st.session_state.transcriptions = []
    
    # Menu de navegação
    selected = option_menu(
        menu_title=None,
        options=["📁 Importação", "📊 Análise Quantitativa", "🔍 Análise Qualitativa", "📚 Documentação"],
        icons=["upload", "bar-chart", "search", "book"],
        menu_icon="cast",
        default_index=0,
        orientation="horizontal",
        styles={
            "container": {"padding": "0!important", "background-color": "#fafafa"},
            "icon": {"color": "#FF6B6B", "font-size": "18px"},
            "nav-link": {
                "font-size": "16px",
                "text-align": "center",
                "margin": "0px",
                "--hover-color": "#eee",
            },
            "nav-link-selected": {"background-color": "#FF6B6B"},
        },
    )
    
    if selected == "📁 Importação":
        show_import_tab()
    elif selected == "📊 Análise Quantitativa":
        show_quantitative_analysis()
    elif selected == "🔍 Análise Qualitativa":
        show_qualitative_analysis()
    elif selected == "📚 Documentação":
        show_documentation()

def show_import_tab():
    st.markdown('<div class="upload-section">', unsafe_allow_html=True)
    st.markdown("### 📁 Importação de Arquivos de Áudio")
    st.markdown("Faça upload de arquivos MP3 individuais ou arquivos ZIP contendo múltiplos MP3")
    st.markdown('</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🎵 Upload de Arquivo MP3")
        uploaded_file = st.file_uploader(
            "Escolha um arquivo MP3",
            type=['mp3'],
            help="Selecione um arquivo de áudio MP3 para transcrição"
        )
        
        if uploaded_file is not None:
            if st.button("🚀 Transcrever Arquivo", type="primary"):
                with st.spinner("Transcrevendo áudio... Isso pode levar alguns minutos."):
                    transcription = st.session_state.analyzer.transcribe_audio(uploaded_file)
                    
                    new_transcription = {
                        'arquivo': uploaded_file.name,
                        'transcricao': transcription,
                        'timestamp': datetime.now(),
                        'tipo': 'arquivo_unico'
                    }
                    
                    st.session_state.transcriptions.append(new_transcription)
                    st.success(f"✅ Transcrição concluída para {uploaded_file.name}!")
                    
                    with st.expander("📝 Ver Transcrição"):
                        st.write(transcription)
    
    with col2:
        st.markdown("#### 📦 Upload de Arquivo ZIP")
        uploaded_zip = st.file_uploader(
            "Escolha um arquivo ZIP com MP3s",
            type=['zip'],
            help="Selecione um arquivo ZIP contendo múltiplos arquivos MP3"
        )
        
        if uploaded_zip is not None:
            if st.button("🚀 Transcrever ZIP", type="primary"):
                with st.spinner("Extraindo e transcrevendo arquivos... Isso pode levar vários minutos."):
                    transcriptions = st.session_state.analyzer.extract_zip_and_transcribe(uploaded_zip)
                    
                    for transcription in transcriptions:
                        transcription['tipo'] = 'arquivo_zip'
                        st.session_state.transcriptions.append(transcription)
                    
                    st.success(f"✅ {len(transcriptions)} arquivos transcritos com sucesso!")
                    
                    for i, trans in enumerate(transcriptions):
                        with st.expander(f"📝 {trans['arquivo']}"):
                            st.write(trans['transcricao'])
    
    # Mostrar transcrições existentes
    if st.session_state.transcriptions:
        st.markdown("---")
        st.markdown("### 📋 Transcrições Realizadas")
        
        df = pd.DataFrame(st.session_state.transcriptions)
        st.dataframe(
            df[['arquivo', 'timestamp', 'tipo']],
            use_container_width=True
        )
        
        if st.button("🗑️ Limpar Todas as Transcrições"):
            st.session_state.transcriptions = []
            st.rerun()

def show_quantitative_analysis():
    st.markdown("### 📊 Análise Quantitativa")
    
    if not st.session_state.transcriptions:
        st.warning("⚠️ Nenhuma transcrição disponível. Faça upload de arquivos na aba de Importação.")
        return
    
    # Combinar todas as transcrições
    all_text = " ".join([t['transcricao'] for t in st.session_state.transcriptions])
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total de Palavras", len(all_text.split()))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total de Caracteres", len(all_text))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Arquivos Processados", len(st.session_state.transcriptions))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        reading_time = len(all_text.split()) / 200  # 200 palavras por minuto
        st.metric("Tempo de Leitura", f"{reading_time:.1f} min")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Análise de frequência de palavras
    st.markdown("#### 📈 Análise de Frequência de Palavras")
    
    words = re.findall(r'\b\w+\b', all_text.lower())
    word_freq = Counter(words)
    
    # Remover palavras muito comuns
    stop_words = {'de', 'a', 'o', 'que', 'e', 'do', 'da', 'em', 'um', 'para', 'é', 'com', 'não', 'uma', 'os', 'no', 'se', 'na', 'por', 'mais', 'as', 'dos', 'como', 'mas', 'foi', 'ao', 'ele', 'das', 'tem', 'à', 'seu', 'sua', 'ou', 'ser', 'quando', 'muito', 'há', 'nos', 'já', 'está', 'eu', 'também', 'só', 'pelo', 'pela', 'até', 'isso', 'ela', 'entre', 'era', 'depois', 'sem', 'mesmo', 'aos', 'ter', 'seus', 'suas', 'numa', 'pelos', 'pelas', 'esse', 'eles', 'essa', 'num', 'nem', 'suas', 'meu', 'às', 'minha', 'têm', 'numa', 'pelos', 'pelas', 'sua', 'seu', 'dela', 'dele', 'outros', 'outras'}
    
    filtered_words = {word: count for word, count in word_freq.items() if word not in stop_words and len(word) > 2}
    top_words = dict(sorted(filtered_words.items(), key=lambda x: x[1], reverse=True)[:20])
    
    col1, col2 = st.columns(2)
    
    with col1:
        if top_words:
            fig = px.bar(
                x=list(top_words.values()),
                y=list(top_words.keys()),
                orientation='h',
                title="Top 20 Palavras Mais Frequentes",
                color=list(top_words.values()),
                color_continuous_scale="Viridis"
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Nuvem de palavras
        if len(filtered_words) > 0:
            try:
                wordcloud = WordCloud(
                    width=400, 
                    height=300, 
                    background_color='white',
                    colormap='viridis'
                ).generate_from_frequencies(filtered_words)
                
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis('off')
                plt.title("Nuvem de Palavras")
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Erro ao gerar nuvem de palavras: {e}")
    
    # Análise com Groq
    st.markdown("#### 🤖 Análise Quantitativa com IA")
    
    if st.button("🚀 Gerar Análise Quantitativa", type="primary"):
        with st.spinner("Gerando análise quantitativa com IA..."):
            analysis = st.session_state.analyzer.analyze_with_groq(all_text, "quantitative")
            
            st.markdown('<div class="analysis-card">', unsafe_allow_html=True)
            st.markdown(analysis)
            st.markdown('</div>', unsafe_allow_html=True)

def show_qualitative_analysis():
    st.markdown("### 🔍 Análise Qualitativa")
    
    if not st.session_state.transcriptions:
        st.warning("⚠️ Nenhuma transcrição disponível. Faça upload de arquivos na aba de Importação.")
        return
    
    # Seletor de arquivo para análise individual
    st.markdown("#### 📝 Selecionar Arquivo para Análise")
    
    analysis_option = st.radio(
        "Escolha o tipo de análise:",
        ["Análise de Todos os Arquivos", "Análise de Arquivo Individual"]
    )
    
    if analysis_option == "Análise de Arquivo Individual":
        selected_file = st.selectbox(
            "Selecione um arquivo:",
            options=range(len(st.session_state.transcriptions)),
            format_func=lambda x: st.session_state.transcriptions[x]['arquivo']
        )
        
        selected_text = st.session_state.transcriptions[selected_file]['transcricao']
        
        with st.expander("📄 Ver Transcrição Selecionada"):
            st.write(selected_text)
    else:
        selected_text = " ".join([t['transcricao'] for t in st.session_state.transcriptions])
    
    # Análise qualitativa
    st.markdown("#### 🎯 Análise Qualitativa Detalhada")
    
    if st.button("🚀 Gerar Análise Qualitativa", type="primary"):
        with st.spinner("Gerando análise qualitativa detalhada com IA..."):
            analysis = st.session_state.analyzer.analyze_with_groq(selected_text, "qualitative")
            
            st.markdown('<div class="analysis-card">', unsafe_allow_html=True)
            st.markdown(analysis)
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Métricas de legibilidade
    st.markdown("#### 📚 Métricas de Legibilidade")
    
    col1, col2, col3 = st.columns(3)
    
    try:
        with col1:
            flesch_score = textstat.flesch_reading_ease(selected_text)
            st.metric("Índice Flesch", f"{flesch_score:.1f}")
            
            if flesch_score >= 90:
                st.success("Muito fácil de ler")
            elif flesch_score >= 80:
                st.info("Fácil de ler")
            elif flesch_score >= 70:
                st.warning("Razoavelmente fácil")
            else:
                st.error("Difícil de ler")
        
        with col2:
            avg_sentence_length = textstat.avg_sentence_length(selected_text)
            st.metric("Palavras por Frase", f"{avg_sentence_length:.1f}")
        
        with col3:
            syllable_count = textstat.syllable_count(selected_text)
            st.metric("Total de Sílabas", syllable_count)
    except Exception as e:
        st.error(f"Erro ao calcular métricas: {e}")

def show_documentation():
    st.markdown("### 📚 Documentação da Ferramenta")
    
    st.markdown("""
    ## 🎯 Visão Geral
    
    Esta ferramenta foi desenvolvida para transcrever arquivos de áudio e realizar análises avançadas dos textos resultantes. 
    Utiliza tecnologias de ponta como Whisper para transcrição, Streamlit para interface e Groq API para análises inteligentes.
    
    ## 🚀 Funcionalidades Principais
    
    ### 📁 Importação de Arquivos
    - **Upload Individual**: Transcreva arquivos MP3 individuais
    - **Upload em Lote**: Processe múltiplos arquivos através de arquivos ZIP
    - **Suporte Completo**: Compatível com diversos formatos de áudio MP3
    
    ### 📊 Análise Quantitativa
    - **Métricas Básicas**: Contagem de palavras, caracteres e tempo de leitura
    - **Frequência de Palavras**: Identificação das palavras mais utilizadas
    - **Visualizações**: Gráficos interativos e nuvens de palavras
    - **Análise com IA**: Insights quantitativos gerados por inteligência artificial
    
    ### 🔍 Análise Qualitativa
    - **Análise Individual**: Examine arquivos específicos em detalhes
    - **Análise Consolidada**: Visão geral de todos os arquivos processados
    - **Insights Comportamentais**: Identificação de padrões e tendências
    - **Métricas de Legibilidade**: Avaliação da complexidade do texto
    
    ## 🛠️ Tecnologias Utilizadas
    
    ### 🎙️ Whisper (OpenAI)
    - **Modelo**: Base model para transcrição precisa
    - **Suporte Multilíngue**: Reconhecimento automático de idiomas
    - **Alta Precisão**: Tecnologia state-of-the-art para speech-to-text
    
    ### 🌐 Streamlit
    - **Interface Moderna**: Design responsivo e intuitivo
    - **Componentes Interativos**: Gráficos e visualizações dinâmicas
    - **Deploy Local**: Execução segura em ambiente local
    
    ### 🤖 Groq API
    - **Modelo**: Mixtral-8x7b-32768 para análises avançadas
    - **Análises Contextuais**: Compreensão profunda do conteúdo
    - **Insights Acionáveis**: Recomendações práticas e estratégicas
    
    ## 📈 Tipos de Análise
    
    ### Análise Quantitativa
    1. **Métricas Estatísticas**
       - Contagem de palavras e caracteres
       - Frequência de termos específicos
       - Distribuição de temas
    
    2. **Visualizações**
       - Gráficos de barras para frequência
       - Nuvens de palavras interativas
       - Métricas de engajamento
    
    3. **Dados Demográficos**
       - Inferência de características do público
       - Padrões de comunicação
       - Tendências temporais
    
    ### Análise Qualitativa
    1. **Análise de Sentimento**
       - Identificação de emoções predominantes
       - Polaridade do conteúdo
       - Intensidade emocional
    
    2. **Temas e Insights**
       - Extração de temas principais
       - Identificação de padrões comportamentais
       - Análise de contexto e significado
    
    3. **Recomendações Estratégicas**
       - Sugestões de melhoria
       - Pontos de atenção
       - Oportunidades identificadas
    
    ## 🔧 Como Usar
    
    ### Passo 1: Importação
    1. Acesse a aba "📁 Importação"
    2. Escolha entre upload individual ou em lote
    3. Aguarde o processamento da transcrição
    
    ### Passo 2: Análise Quantitativa
    1. Vá para "📊 Análise Quantitativa"
    2. Visualize métricas automáticas
    3. Gere análise com IA clicando no botão correspondente
    
    ### Passo 3: Análise Qualitativa
    1. Acesse "🔍 Análise Qualitativa"
    2. Escolha entre análise individual ou consolidada
    3. Gere insights detalhados com IA
    
    ## ⚡ Dicas de Performance
    
    - **Arquivos Grandes**: Para arquivos muito grandes, considere dividir em partes menores
    - **Qualidade do Áudio**: Áudios com melhor qualidade geram transcrições mais precisas
    - **Idioma**: A ferramenta funciona melhor com português e inglês
    - **Formato**: MP3 é o formato recomendado para melhor compatibilidade
    
    ## 🔒 Segurança e Privacidade
    
    - **Processamento Local**: Toda transcrição é feita localmente
    - **Dados Temporários**: Arquivos são processados em memória temporária
    - **API Segura**: Conexão criptografada com Groq API
    - **Sem Armazenamento**: Nenhum dado é armazenado permanentemente
    
    ## 🆘 Solução de Problemas
    
    ### Problemas Comuns
    1. **Erro de Transcrição**: Verifique se o arquivo é um MP3 válido
    2. **Análise Lenta**: Arquivos grandes podem demorar mais para processar
    3. **Erro de API**: Verifique a conexão com internet
    
    ### Suporte
    - Verifique os logs no terminal para erros detalhados
    - Reinicie a aplicação se necessário
    - Certifique-se de que todas as dependências estão instaladas
    
    ## 📊 Limitações
    
    - **Tamanho de Arquivo**: Recomendado até 100MB por arquivo
    - **Duração**: Áudios muito longos (>2h) podem ter performance reduzida
    - **Idiomas**: Otimizado para português e inglês
    - **Formato**: Suporte principal para MP3
    
    ---
    
    **Desenvolvido com ❤️ usando as melhores práticas de desenvolvimento e análise de dados.**
    """)

if __name__ == "__main__":
    main()