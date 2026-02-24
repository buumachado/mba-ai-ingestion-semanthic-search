# Sistema RAG - Chat com Documentos

Sistema simples de perguntas e respostas sobre documentos usando embeddings e busca vetorial.

## Pré-requisitos

1. **PostgreSQL com pgvector** (usar docker-compose na raiz do projeto):
   ```bash
   docker-compose up -d
   ```

2. **Configurar variáveis de ambiente**:
   Crie um arquivo `.env` na raiz com:
   ```env
   GOOGLE_API_KEY=sua_chave_do_google_gemini
   PGVECTOR_URL=postgresql+psycopg://postgres:postgres@localhost:5433/rag
   PGVECTOR_COLLECTION=documents_collection
   ```

3. **Instalar dependências**:
   ```bash
   pip install -r requirements.txt
   ```

## Como usar

### 1. Fazer Ingestion (Carregar Documentos)

1. **Coloque seus arquivos** na pasta `src/files/`:
   - Arquivos suportados: `.pdf` e `.txt`
   - Exemplo: `src/files/meu_documento.pdf`

2. **Execute o script de ingestion**:
   ```bash
   cd src
   python ingestion.py
   ```

   O script vai:
   - Carregar todos os arquivos da pasta `files/`
   - Dividir em chunks de texto
   - Gerar embeddings usando Google Gemini
   - Salvar no banco PostgreSQL

### 2. Usar o Chat

**Execute o chat**:
```bash
cd src
python chat.py
```

**Comandos disponíveis no chat**:
- Digite sua pergunta e pressione Enter
- `/help` - Mostra ajuda
- `/sources` - Mostra as fontes da última resposta
- `/quit` ou `/exit` - Sair do chat

## Exemplo de uso

```bash
# 1. Subir o banco
docker-compose up -d

# 2. Fazer ingestion
cd src
python ingestion.py

# 3. Usar o chat
python chat.py
```

## Estrutura de arquivos

```
src/
├── ingestion.py     # Script para carregar documentos
├── chat.py         # Interface do chat
├── files/          # Coloque seus documentos aqui
│   ├── documento1.pdf
│   └── documento2.txt
└── prompts/
    └── rag_prompt_v1.0.txt  # Template do prompt