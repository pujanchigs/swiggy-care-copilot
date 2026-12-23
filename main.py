"""Entry point.  python main.py         -> make data, clean it, train models
                 python main.py serve   -> start the website and API
                 python main.py chat    -> chat in the terminal"""
import sys


def build():
    import data
    import generate_data
    import train
    generate_data.main()
    data.main()
    train.main()
    print("\nDone. Now run:  python main.py serve")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "build"
    if command == "build":
        build()
    elif command == "serve":
        import uvicorn
        print("Open http://127.0.0.1:8000  (API docs: http://127.0.0.1:8000/docs)")
        uvicorn.run("api:app", host="127.0.0.1", port=8000)
    elif command == "chat":
        from agent import CareAgent
        agent = CareAgent()
        print("Type your problem. Type 'exit' to stop.")
        while (message := input("You: ").strip()) != "exit":
            if message:
                print("Bot:", agent.chat("terminal", message)["reply"])
    else:
        print(__doc__)
