import os
from datetime import datetime

from fastapi import FastAPI, Depends, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base, Session
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./hcp_crm.db",
)

if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
else:
    engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

app = FastAPI(title="AI-First CRM HCP Module")

# --- Database models ---

class Interaction(Base):
    __tablename__ = "interactions"
    id = Column(Integer, primary_key=True, index=True)
    hcp_name = Column(String(255), nullable=False)
    interaction_type = Column(String(100), nullable=False)
    topics = Column(Text, nullable=False)
    sentiment = Column(String(20), nullable=False)
    materials_shared = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class FollowUpTask(Base):
    __tablename__ = "follow_up_tasks"
    id = Column(Integer, primary_key=True, index=True)
    hcp_name = Column(String(255), nullable=False)
    action = Column(String(255), nullable=False)
    timeframe = Column(String(100), nullable=False)
    status = Column(String(50), default="Pending")
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class ProductInfo(Base):
    __tablename__ = "product_info"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    content = Column(Text, nullable=False)
    source = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

# --- Database helpers ---

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# --- 1. Define the 5 LangGraph Tools ---

@tool
def log_interaction(hcp_name: str, interaction_type: str, topics: str, sentiment: Literal["Positive", "Neutral", "Negative"], materials_shared: Optional[str] = None) -> str:
    """
    Logs a new interaction with a Healthcare Professional (HCP).
    Use this when the user wants to record a meeting, call, or email.
    """
    db = SessionLocal()
    try:
        interaction = Interaction(
            hcp_name=hcp_name,
            interaction_type=interaction_type,
            topics=topics,
            sentiment=sentiment,
            materials_shared=materials_shared,
        )
        db.add(interaction)
        db.commit()
        db.refresh(interaction)
        return f"Successfully logged {interaction_type} with {hcp_name}. Sentiment: {sentiment}."
    finally:
        db.close()

@tool
def edit_interaction(interaction_id: int, field_to_update: str, new_value: str) -> str:
    """
    Edits an existing logged interaction.
    Use this when the user wants to correct or update a past log.
    """
    db = SessionLocal()
    try:
        interaction = db.get(Interaction, interaction_id)
        if not interaction:
            return f"Interaction {interaction_id} not found."
        if not hasattr(interaction, field_to_update):
            return f"Field {field_to_update} does not exist."
        setattr(interaction, field_to_update, new_value)
        interaction.updated_at = datetime.utcnow()
        db.commit()
        return f"Updated interaction {interaction_id}: set {field_to_update} to {new_value}."
    finally:
        db.close()

@tool
def get_hcp_history(hcp_name: str) -> str:
    """Retrieves the interaction history for a specific HCP."""
    db = SessionLocal()
    try:
        interactions = db.query(Interaction).filter(Interaction.hcp_name == hcp_name).all()
        if not interactions:
            return f"No history found for {hcp_name}."
        return f"Retrieved {len(interactions)} interactions for {hcp_name}."
    finally:
        db.close()

@tool
def schedule_follow_up(hcp_name: str, action: str, timeframe: str) -> str:
    """Schedules a follow-up task or reminder regarding an HCP."""
    db = SessionLocal()
    try:
        task = FollowUpTask(
            hcp_name=hcp_name,
            action=action,
            timeframe=timeframe,
            status="Pending",
        )
        db.add(task)
        db.commit()
        db.refresh(task)
        return f"Scheduled follow-up task {task.id}: {action} with {hcp_name} in {timeframe}."
    finally:
        db.close()

@tool
def search_product_info(query: str) -> str:
    """Searches product brochures and manuals for specific life science data."""
    db = SessionLocal()
    try:
        results = db.query(ProductInfo).filter(
            ProductInfo.title.ilike(f"%{query}%") |
            ProductInfo.content.ilike(f"%{query}%")
        ).limit(5).all()
        if not results:
            return f"No product information found for query: {query}."
        titles = ", ".join([item.title for item in results])
        return f"Found product info for query '{query}': {titles}."
    finally:
        db.close()

tools = [
    log_interaction,
    edit_interaction,
    get_hcp_history,
    schedule_follow_up,
    search_product_info,
]

# --- 2. Initialize Groq LLM & LangGraph Agent ---

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if GROQ_API_KEY:
    llm = ChatGroq(model="gemma2-9b-it", temperature=0)
    agent_executor = create_react_agent(llm, tools)
else:
    class DummyAgentExecutor:
        def invoke(self, *_args, **_kwargs):
            return {"messages": [{"content": "GROQ API key not configured. Set GROQ_API_KEY to enable AI chat."}]}

    agent_executor = DummyAgentExecutor()

# --- 3. FastAPI Request / Response Models ---

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str

class InteractionBase(BaseModel):
    hcp_name: str = Field(..., example="Dr. Smith")
    interaction_type: str = Field(..., example="Call")
    topics: str = Field(..., example="Product efficacy, side effects")
    sentiment: Literal["Positive", "Neutral", "Negative"]
    materials_shared: Optional[str] = Field(None, example="Brochure and study summary")

class InteractionCreate(InteractionBase):
    pass

class InteractionUpdate(BaseModel):
    hcp_name: Optional[str]
    interaction_type: Optional[str]
    topics: Optional[str]
    sentiment: Optional[Literal["Positive", "Neutral", "Negative"]]
    materials_shared: Optional[str]

class InteractionOut(InteractionBase):
    id: int
    created_at: datetime
    updated_at: datetime

class FollowUpTaskBase(BaseModel):
    hcp_name: str = Field(..., example="Dr. Smith")
    action: str = Field(..., example="Send updated label")
    timeframe: str = Field(..., example="Next week")
    status: Optional[str] = Field("Pending", example="Pending")
    notes: Optional[str] = Field(None, example="Discuss additional clinical data.")

class FollowUpTaskCreate(FollowUpTaskBase):
    pass

class FollowUpTaskUpdate(BaseModel):
    hcp_name: Optional[str]
    action: Optional[str]
    timeframe: Optional[str]
    status: Optional[str]
    notes: Optional[str]

class FollowUpTaskOut(FollowUpTaskBase):
    id: int
    created_at: datetime
    updated_at: datetime

class ProductInfoBase(BaseModel):
    title: str = Field(..., example="Drug X Brochure")
    content: str = Field(..., example="Indications, dosing, safety information...")
    source: Optional[str] = Field(None, example="Internal brochure")

class ProductInfoCreate(ProductInfoBase):
    pass

class ProductInfoOut(ProductInfoBase):
    id: int
    created_at: datetime

# --- 4. Standard CRUD Endpoints ---

@app.post("/api/interactions", response_model=InteractionOut)
async def create_interaction(interaction: InteractionCreate, db: Session = Depends(get_db)):
    db_interaction = Interaction(**interaction.dict())
    db.add(db_interaction)
    db.commit()
    db.refresh(db_interaction)
    return InteractionOut(
        id=db_interaction.id,
        hcp_name=db_interaction.hcp_name,
        interaction_type=db_interaction.interaction_type,
        topics=db_interaction.topics,
        sentiment=db_interaction.sentiment,
        materials_shared=db_interaction.materials_shared,
        created_at=db_interaction.created_at,
        updated_at=db_interaction.updated_at,
    )

@app.get("/api/interactions", response_model=List[InteractionOut])
async def list_interactions(db: Session = Depends(get_db)):
    interactions = db.query(Interaction).all()
    return [
        InteractionOut(
            id=interaction.id,
            hcp_name=interaction.hcp_name,
            interaction_type=interaction.interaction_type,
            topics=interaction.topics,
            sentiment=interaction.sentiment,
            materials_shared=interaction.materials_shared,
            created_at=interaction.created_at,
            updated_at=interaction.updated_at,
        )
        for interaction in interactions
    ]

@app.get("/api/interactions/{interaction_id}", response_model=InteractionOut)
async def get_interaction(interaction_id: int, db: Session = Depends(get_db)):
    interaction = db.get(Interaction, interaction_id)
    if not interaction:
        raise HTTPException(status_code=404, detail="Interaction not found")
    return InteractionOut(
        id=interaction.id,
        hcp_name=interaction.hcp_name,
        interaction_type=interaction.interaction_type,
        topics=interaction.topics,
        sentiment=interaction.sentiment,
        materials_shared=interaction.materials_shared,
        created_at=interaction.created_at,
        updated_at=interaction.updated_at,
    )

@app.put("/api/interactions/{interaction_id}", response_model=InteractionOut)
async def update_interaction(interaction_id: int, updates: InteractionUpdate, db: Session = Depends(get_db)):
    interaction = db.get(Interaction, interaction_id)
    if not interaction:
        raise HTTPException(status_code=404, detail="Interaction not found")
    updated_data = updates.dict(exclude_unset=True)
    for key, value in updated_data.items():
        setattr(interaction, key, value)
    interaction.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(interaction)
    return InteractionOut(
        id=interaction.id,
        hcp_name=interaction.hcp_name,
        interaction_type=interaction.interaction_type,
        topics=interaction.topics,
        sentiment=interaction.sentiment,
        materials_shared=interaction.materials_shared,
        created_at=interaction.created_at,
        updated_at=interaction.updated_at,
    )

@app.delete("/api/interactions/{interaction_id}")
async def delete_interaction(interaction_id: int, db: Session = Depends(get_db)):
    interaction = db.get(Interaction, interaction_id)
    if not interaction:
        raise HTTPException(status_code=404, detail="Interaction not found")
    db.delete(interaction)
    db.commit()
    return {"detail": "Interaction deleted"}

# --- 5. Follow-up Task Endpoints ---

@app.post("/api/followups", response_model=FollowUpTaskOut)
async def create_follow_up(task: FollowUpTaskCreate, db: Session = Depends(get_db)):
    db_task = FollowUpTask(**task.dict())
    db.add(db_task)
    db.commit()
    db.refresh(db_task)
    return FollowUpTaskOut(
        id=db_task.id,
        hcp_name=db_task.hcp_name,
        action=db_task.action,
        timeframe=db_task.timeframe,
        status=db_task.status,
        notes=db_task.notes,
        created_at=db_task.created_at,
        updated_at=db_task.updated_at,
    )

@app.get("/api/followups", response_model=List[FollowUpTaskOut])
async def list_follow_ups(db: Session = Depends(get_db)):
    tasks = db.query(FollowUpTask).all()
    return [
        FollowUpTaskOut(
            id=task.id,
            hcp_name=task.hcp_name,
            action=task.action,
            timeframe=task.timeframe,
            status=task.status,
            notes=task.notes,
            created_at=task.created_at,
            updated_at=task.updated_at,
        )
        for task in tasks
    ]

@app.get("/api/followups/{task_id}", response_model=FollowUpTaskOut)
async def get_follow_up(task_id: int, db: Session = Depends(get_db)):
    task = db.get(FollowUpTask, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Follow-up task not found")
    return FollowUpTaskOut(
        id=task.id,
        hcp_name=task.hcp_name,
        action=task.action,
        timeframe=task.timeframe,
        status=task.status,
        notes=task.notes,
        created_at=task.created_at,
        updated_at=task.updated_at,
    )

@app.put("/api/followups/{task_id}", response_model=FollowUpTaskOut)
async def update_follow_up(task_id: int, updates: FollowUpTaskUpdate, db: Session = Depends(get_db)):
    task = db.get(FollowUpTask, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Follow-up task not found")
    updated_data = updates.dict(exclude_unset=True)
    for key, value in updated_data.items():
        setattr(task, key, value)
    task.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(task)
    return FollowUpTaskOut(
        id=task.id,
        hcp_name=task.hcp_name,
        action=task.action,
        timeframe=task.timeframe,
        status=task.status,
        notes=task.notes,
        created_at=task.created_at,
        updated_at=task.updated_at,
    )

@app.delete("/api/followups/{task_id}")
async def delete_follow_up(task_id: int, db: Session = Depends(get_db)):
    task = db.get(FollowUpTask, task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Follow-up task not found")
    db.delete(task)
    db.commit()
    return {"detail": "Follow-up task deleted"}

# --- 6. Product Info Endpoints ---

@app.post("/api/product-info", response_model=ProductInfoOut)
async def create_product_info(product: ProductInfoCreate, db: Session = Depends(get_db)):
    db_product = ProductInfo(**product.dict())
    db.add(db_product)
    db.commit()
    db.refresh(db_product)
    return ProductInfoOut(
        id=db_product.id,
        title=db_product.title,
        content=db_product.content,
        source=db_product.source,
        created_at=db_product.created_at,
    )

@app.get("/api/product-info", response_model=List[ProductInfoOut])
async def list_product_info(db: Session = Depends(get_db)):
    products = db.query(ProductInfo).all()
    return [
        ProductInfoOut(
            id=product.id,
            title=product.title,
            content=product.content,
            source=product.source,
            created_at=product.created_at,
        )
        for product in products
    ]

@app.get("/api/product-info/search", response_model=List[ProductInfoOut])
async def search_product_info_endpoint(query: str, db: Session = Depends(get_db)):
    results = db.query(ProductInfo).filter(
        ProductInfo.title.ilike(f"%{query}%") |
        ProductInfo.content.ilike(f"%{query}%")
    ).limit(10).all()
    return [
        ProductInfoOut(
            id=item.id,
            title=item.title,
            content=item.content,
            source=item.source,
            created_at=item.created_at,
        )
        for item in results
    ]

# --- 7. AI Chat Endpoint ---

@app.post("/api/chat", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest):
    try:
        result = agent_executor.invoke({"messages": [("user", request.message)]})
        final_response = result["messages"][-1].content
        return ChatResponse(response=final_response)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
async def root_page():
    return """
    <!DOCTYPE html>
    <html lang="en">
      <head>
        <meta charset="UTF-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0" />
        <title>AI-First CRM HCP Module</title>
        <style>
          body { font-family: Arial, sans-serif; margin: 0; padding: 0; background: #f6f8fb; color: #202124; }
          header { background: #1f4b8f; color: white; padding: 36px 24px; text-align: center; }
          main { max-width: 980px; margin: 24px auto; padding: 0 24px; }
          h1 { margin: 0; font-size: 2.8rem; }
          .tagline { margin: 16px 0 0; font-size: 1.1rem; opacity: 0.85; }
          section { background: white; border-radius: 16px; padding: 24px; margin-top: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.08); }
          .grid { display: grid; gap: 18px; grid-template-columns: repeat(auto-fit,minmax(240px,1fr)); }
          .card { border: 1px solid #e1e4ea; border-radius: 12px; padding: 18px; }
          a.button { display: inline-block; margin-top: 16px; padding: 12px 24px; background: #1f4b8f; color: white; text-decoration: none; border-radius: 8px; }
          footer { text-align: center; margin: 40px 0 24px; color: #5f6673; }
        </style>
      </head>
      <body>
        <header>
          <h1>AI-First CRM HCP Module</h1>
          <p class="tagline">Convert healthcare engagement into profitable growth with smart interaction logging, follow-up automation, and AI-assisted product support.</p>
        </header>
        <main>
          <section>
            <h2>What this service does</h2>
            <p>This application helps medical representatives and life science teams manage Healthcare Professional (HCP) interactions more efficiently.</p>
            <ul>
              <li><strong>Record meetings, calls, and emails</strong> instantly with structured interaction logs.</li>
              <li><strong>Track follow-up tasks</strong> so no opportunity is missed.</li>
              <li><strong>Search product content</strong> and brochures from your knowledge base.</li>
              <li><strong>Use AI chat</strong> for fast recommendations, summaries, or guidance.</li>
            </ul>
          </section>
          <section>
            <h2>Why it’s profitable</h2>
            <div class="grid">
              <div class="card">
                <h3>Faster decision-making</h3>
                <p>Sales and medical teams get quick access to interaction history and product information, improving outreach and closing rates.</p>
              </div>
              <div class="card">
                <h3>Better follow-up</h3>
                <p>Automated follow-up tasks keep your team on schedule with HCPs and reduce lost revenue from missed opportunities.</p>
              </div>
              <div class="card">
                <h3>AI-assisted support</h3>
                <p>AI chat helps generate summaries, answer questions, and route tasks directly from natural language input.</p>
              </div>
            </div>
          </section>
          <section>
            <h2>How to use this app</h2>
            <ol>
              <li>Open the interactive API interface at <a href="/docs">/docs</a>.</li>
              <li>Try the endpoints like <strong>POST /api/interactions</strong> to save an HCP meeting.</li>
              <li>Create follow-ups with <strong>POST /api/followups</strong> to track next actions.</li>
              <li>Search products with <strong>GET /api/product-info/search?query=...</strong>.</li>
              <li>Send a chat request to <strong>POST /api/chat</strong> for AI assistance.</li>
            </ol>
            <p>Use this platform as the backend for your website or service offering, and link it to a custom frontend later.</p>
          </section>
          <section>
            <h2>Try it now</h2>
            <p>To start using the service immediately, open the interactive API explorer:</p>
            <a class="button" href="/docs">Open API Docs</a>
          </section>
        </main>
        <footer>
          Built for healthcare CRM, HCP engagement, and AI-assisted service automation.
        </footer>
      </body>
    </html>
    """

@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "AI-First CRM HCP Module is running"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
