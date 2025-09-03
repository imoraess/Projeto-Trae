@echo off
echo ========================================
echo  Iniciando Ferramenta de Transcricao
echo ========================================
echo.

REM Verificar se o ambiente virtual existe
if not exist "venv\Scripts\activate.bat" (
    echo ERRO: Ambiente virtual nao encontrado!
    echo Execute 'install.bat' primeiro.
    pause
    exit /b 1
)

REM Ativar ambiente virtual
echo Ativando ambiente virtual...
call venv\Scripts\activate.bat

REM Verificar se o arquivo app.py existe
if not exist "app.py" (
    echo ERRO: Arquivo app.py nao encontrado!
    pause
    exit /b 1
)

echo ✓ Iniciando aplicacao...
echo ✓ A aplicacao abrira automaticamente no navegador
echo ✓ URL: http://localhost:8501
echo.
echo Para parar a aplicacao, pressione Ctrl+C
echo.

REM Executar aplicação
streamlit run app.py

echo.
echo Aplicacao encerrada.
pause