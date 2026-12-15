# Two-Tool AI Agent: Local Database and Web Search

## 1. Project Overview

This project demonstrates a simple AI-powered tool-calling agent developed using Python and Hugging Face Transformers.

The agent uses a locally running open-source language model, Qwen2.5-0.5B-Instruct, to understand user questions and select an appropriate Python function.

The application provides two tools:

1. **Local Product Price Lookup:** Retrieves product prices from a local JSON database.
2. **Web Search:** Searches the internet using the DuckDuckGo Search library.

The project demonstrates how an AI model can select external tools, execute functions through Python, receive observations, and generate responses based on retrieved information.

No Ollama or OpenAI API is used.

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Hugging Face Transformers | Loads and runs the AI model |
| Qwen2.5-0.5B-Instruct | Understands user requests and selects tools |
| PyTorch | Executes the AI model locally |
| DuckDuckGo Search (ddgs) | Retrieves web search results |
| JSON | Stores local product information |

## 3. Project Structure

```text
ai_tool_calling_agent/
│
├── main.py
├── products.json
├── requirements.txt
└── README.md
```

### File descriptions

- `main.py`: Contains the AI model, tool definitions, tool execution logic, and the complete tool-use loop.
- `products.json`: Stores product names, prices, and currencies.
- `requirements.txt`: Contains the Python dependencies.
- `README.md`: Documents the project architecture, workflow, installation, and execution.

## 4. Available Tools

### Tool 1: Local Product Price Lookup

Function:

```python
get_product_price(product_name)
```

Purpose:

Searches the local `products.json` file and retrieves the corresponding product information.

Example:

```python
get_product_price("Laptop")
```

Expected result:

```json
{
    "found": true,
    "name": "Laptop",
    "price": 65000,
    "currency": "BTN"
}
```

If the product does not exist, the function returns a not-found message.

### Tool 2: Web Search

Function:

```python
web_search(query)
```

Purpose:

Uses the DuckDuckGo Search library to retrieve relevant internet search results.

The function returns:

- Page title
- Source URL
- Search snippet

Example:

```python
web_search("Latest developments in Agentic AI")
```

The search results are passed back to the AI model, which uses them to construct a response.

The web search function retrieves search results rather than automatically reading the complete contents of every webpage.

## 5. How the Tool-Use Loop Works

The application follows five main stages.

### Step 1: User Input

The user enters a natural-language question.

Examples:

- What is the price of a laptop?
- Search the web for recent developments in Agentic AI.

The question is passed to the language model.

### Step 2: AI Tool Selection

The AI model analyses the user's question and decides which tool is appropriate.

For example, when asked about a laptop's price, it selects the local database tool.

When asked to research Agentic AI developments, it selects the web search tool.

The model generates a structured JSON request.

Example:

```json
{
    "tool": "web_search",
    "arguments": {
        "query": "Latest developments in Agentic AI"
    }
}
```

### Step 3: Tool Execution

The Python application validates the generated request and executes the selected function.

For example:

```python
web_search("Latest developments in Agentic AI")
```

The application only allows the predefined tools. The model cannot execute arbitrary Python functions.

### Step 4: Observation

After the tool executes, it returns its result to the Python application.

For web search, the result contains relevant titles, URLs, and snippets.

For local database lookup, the result contains the product name and price.

The result is then passed back to the AI model as additional context.

This stage is called observation because the AI receives information from the external tool.

### Step 5: Final Response

The AI model processes the original question and the tool result to generate a natural-language response.

For example:

User:

"Search the web for recent developments in Agentic AI."

The agent:

1. Selects `web_search()`.
2. Retrieves relevant search results.
3. Receives the search results as observations.
4. Generates a summary with relevant source URLs.

The tool-use cycle is then complete.

## 6. Architecture and Workflow

```text
                 USER QUESTION
                       |
                       v
                 LOCAL AI MODEL
                       |
                       v
                 TOOL SELECTION
                       |
              +--------+--------+
              |                 |
              v                 v
        LOCAL DATABASE       WEB SEARCH
              |                 |
              v                 v
       get_product_price()   web_search()
              |                 |
              v                 v
         products.json      Search Results
              |                 |
              +--------+--------+
                       |
                       v
                TOOL OBSERVATION
                       |
                       v
                 AI MODEL
                       |
                       v
                FINAL RESPONSE
```

## 7. Installation and Execution

### Prerequisites

- Python 3.10 or later
- Internet connection for initial model download and web search
- Sufficient RAM and storage for the language model

### Step 1: Create a virtual environment

```bash
python -m venv venv
```

### Step 2: Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
python main.py
```

The first execution downloads the model from Hugging Face. Subsequent model loading can use the local cache.

## 8. Testing

The application can be tested using the following examples.

| Test | User input | Expected tool |
|---|---|---|
| 1 | What is the price of a laptop? | Local database |
| 2 | How much does a smartphone cost? | Local database |
| 3 | Search for developments in Agentic AI. | Web search |
| 4 | Find information about Python programming. | Web search |
| 5 | What is the price of a camera? | Local database |

For the fifth test, the agent should report that the product is not available in the local database rather than inventing a price.

## 9. Error Handling and Validation

The application includes basic safeguards:

- Validates the requested tool name.
- Checks that tool arguments are valid.
- Handles missing products.
- Handles missing or invalid JSON files.
- Handles web search errors.
- Prevents execution of arbitrary Python functions.
- Handles invalid AI-generated JSON responses.

## 10. Learning Outcomes

Through this project, I learned:

1. How to load and run an open-source language model locally.
2. How an AI model can select between multiple tools.
3. How to connect AI models with Python functions.
4. How to retrieve information from local JSON files.
5. How to integrate web search into an AI agent.
6. How tool results are returned to an AI model.
7. How to validate tool requests and handle execution errors.
8. How the tool-use loop supports more capable Agentic AI applications.

## 11. Limitations and Future Improvements

### Current limitations

- The agent supports only two tools.
- The language model may occasionally generate invalid tool requests.
- Web search results depend on external search service availability.
- Search snippets do not necessarily contain the complete information from a webpage.
- The small language model may sometimes select the wrong tool.

### Future improvements

- Add webpage content extraction.
- Add a third tool for product availability.
- Introduce conversation memory.
- Add a simple Streamlit user interface.
- Improve tool selection and JSON validation.
- Add automated unit tests.
- Support multiple tool calls for more complex requests.

## 12. Conclusion

This project demonstrates a basic multi-tool AI agent using a locally running language model.

Unlike a conventional chatbot that only generates text, this agent can select and execute external Python functions to retrieve information from a local database or the internet.

The separation between AI decision-making, Python tool execution, and observation-based response generation demonstrates the fundamental architecture of a tool-using Agentic AI system.