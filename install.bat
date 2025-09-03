@echo off
echo ========================================
echo  Ferramenta de Transcricao de Audio
echo ========================================
echo.

REM Verificar se Python está instalado
python --version >nul 2>&1
if errorlevel 1 (
    echo ERRO: Python nao encontrado!
    echo Por favor, instale Python 3.8+ primeiro.
    echo Download: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo ✓ Python encontrado!
echo.

REM Criar ambiente virtual
echo Criando ambiente virtual...
python -m venv venv
if errorlevel 1 (
    echo ERRO: Falha ao criar ambiente virtual
    pause
    exit /b 1
)
echo ✓ Ambiente virtual criado!

REM Ativar ambiente virtual
echo Ativando ambiente virtual...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERRO: Falha ao ativar ambiente virtual
    pause
    exit /b 1
)
echo ✓ Ambiente virtual ativado!

REM Atualizar pip
echo Atualizando pip...
python -m pip install --upgrade pip

REM Instalar dependências
echo Instalando dependencias...
pip install streamlit==1.29.0
pip install openai-whisper==20231117
pip install groq==0.4.1
pip install pandas==2.1.4
pip install numpy==1.24.3
pip install plotly==5.17.0
pip install seaborn==0.12.2
pip install matplotlib==3.8.2
pip install wordcloud==1.9.2
pip install textstat==0.7.3
pip install nltk==3.8.1
pip install scipy==1.11.4
pip install streamlit-option-menu==0.3.6
pip install streamlit-aggrid==0.3.4.post3
pip install pydub==0.25.1
pip install ffmpeg-python==0.2.0
pip install langdetect==1.0.9
pip install python-dotenv==1.0.0
pip install sentencepiece==0.1.99
pip install torch==2.1.0
pip install torchaudio==2.1.0

if errorlevel 1 (
    echo ERRO: Falha ao instalar algumas dependencias
    echo Tentando continuar...
)

REM Baixar dados do NLTK
echo Baixando dados do NLTK...
python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('stopwords', quiet=True)"

echo.
echo ========================================
echo ✅ INSTALACAO CONCLUIDA COM SUCESSO!
echo ========================================
echo.
echo Para executar a aplicacao:
echo 1. Clique duas vezes em 'run.bat'
echo 2. Ou execute: streamlit run app.py
echo.
echo A aplicacao abrira automaticamente no navegador!
echo.
pause