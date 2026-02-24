import os
import sys
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.prompts import PromptTemplate
from langgraph.checkpoint.memory import InMemorySaver 
from search import search_documents

def load_prompt_template(version_name: str) -> str:
    """Carrega o conteúdo do template de prompt de um arquivo."""
    prompt_file_path = os.path.join("prompts", version_name)
    try:
        with open(prompt_file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        raise RuntimeError(f"Prompt template file not found: {prompt_file_path}")
    
def main():
    load_dotenv()
    
    PROMPT_VERSION = "rag_prompt_v1.0.txt"

    # Verificar variáveis de ambiente
    for k in ("GOOGLE_API_KEY", "PGVECTOR_URL", "PGVECTOR_COLLECTION"):
        if not os.getenv(k):
            raise RuntimeError(f"Environment variable {k} is not set")
    
    # Inicializar modelo LLM
    llm = init_chat_model(model="gemini-2.5-flash", model_provider="google_genai")
    
    template_content = load_prompt_template(PROMPT_VERSION)

    # Template do prompt conforme especificado
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template=template_content
    )
    
    # Criar chain
    chain = prompt_template | llm
    
    print("="*60)
    print("🤖 Chat RAG - Sistema de Perguntas e Respostas")
    print("="*60)
    print("Digite sua pergunta e pressione Enter.")
    print("Comandos especiais:")
    print("  /help - Mostra esta ajuda")
    print("  /quit ou /exit - Sair do chat")
    print("  /sources - Mostrar fontes da última resposta")
    print("="*60)
    
    last_sources = []
    
    while True:
        try:
            # Receber input do usuário
            user_input = input("\n🔍 Pergunta: ").strip()
            
            # Verificar comandos especiais
            if user_input.lower() in ['/quit', '/exit', 'quit', 'exit']:
                print("\n👋 Até logo!")
                break
            
            if user_input.lower() in ['/help', 'help']:
                print("\n📖 Comandos disponíveis:")
                print("  /help - Mostra esta ajuda")
                print("  /quit ou /exit - Sair do chat")
                print("  /sources - Mostrar fontes da última resposta")
                continue
            
            if user_input.lower() in ['/sources', 'sources']:
                if last_sources:
                    print("\n📚 Fontes da última resposta:")
                    for i, (doc, score) in enumerate(last_sources, 1):
                        print(f"\nFonte {i} (relevância: {score:.2f}):")
                        print(f"Texto: {doc.page_content[:200]}...")
                        if doc.metadata:
                            print("Metadados:", {k: v for k, v in doc.metadata.items() if k != 'source'})
                else:
                    print("\n❌ Nenhuma busca foi realizada ainda.")
                continue
            
            if not user_input:
                print("❌ Por favor, digite uma pergunta.")
                continue
            
            # Buscar documentos relevantes
            print("\n🔄 Buscando informações...")
            try:
                results = search_documents(user_input, k=3)
                last_sources = results
                
                # Concatenar contexto dos documentos encontrados
                context_parts = []
                for doc, score in results:
                    context_parts.append(doc.page_content.strip())
                
                context = "\n\n".join(context_parts)
                
                if not context.strip():
                    print("❌ Não foram encontrados documentos relevantes.")
                    continue
                
                # Gerar resposta usando a chain
                response = chain.invoke({
                    "context": context,
                    "question": user_input
                })
                
                print("\n🤖 Resposta:")
                print("-" * 40)
                print(response.content)
                print("-" * 40)
                
                # Mostrar número de fontes encontradas
                print(f"\n📊 Baseado em {len(results)} fonte(s). Digite '/sources' para ver detalhes.")
                
            except Exception as e:
                print(f"❌ Erro ao processar a pergunta: {str(e)}")
                print("Tente novamente ou verifique sua conexão com o banco de dados.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Saindo do chat...")
            break
        except EOFError:
            print("\n\n👋 Saindo do chat...")
            break
        except Exception as e:
            print(f"\n❌ Erro inesperado: {str(e)}")
            print("Tente novamente.")

if __name__ == "__main__":
    main()
