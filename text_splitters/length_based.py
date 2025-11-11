from langchain.text_splitter import CharacterTextSplitter

text = """
A keyboard is an essential input device used to interact with computers, laptops, and other digital devices. It consists of a set of keys arranged in a specific layout, typically including letters, numbers, symbols, and function keys. The most common layout is the QWERTY format. Keyboards are used for typing text, executing commands, and navigating software. They come in various types, such as mechanical, membrane, wired, and wireless. In modern computing, keyboards play a crucial role in productivity, programming, communication, and gaming, making them one of the most widely used tools in digital environments.
"""

splitter = CharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap = 0,
    separator=""
)

result = splitter.split_text(text)
print(result)