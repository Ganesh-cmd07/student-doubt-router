
import pandas as pd
from pathlib import Path

if __package__:
    from .train import split_dataset, validate_dataset
else:
    from train import split_dataset, validate_dataset

data = [
    # Python Basics — 30 questions
    ("What is the difference between a list and a tuple in Python?", "Python Basics"),
    ("How do I declare a variable in Python?", "Python Basics"),
    ("What is the purpose of the print function?", "Python Basics"),
    ("How can I take input from the user in Python?", "Python Basics"),
    ("What are Python's built-in data types?", "Python Basics"),
    ("How does a for loop work in Python?", "Python Basics"),
    ("What is the difference between == and is?", "Python Basics"),
    ("How do I define a function in Python?", "Python Basics"),
    ("What does the range function return?", "Python Basics"),
    ("How can I convert a string into an integer?", "Python Basics"),
    ("What is a dictionary in Python?", "Python Basics"),
    ("How do I add an element to a list?", "Python Basics"),
    ("What is list slicing in Python?", "Python Basics"),
    ("How does the while loop work?", "Python Basics"),
    ("What is the use of the break statement?", "Python Basics"),
    ("What is the difference between break and continue?", "Python Basics"),
    ("How do I handle exceptions using try and except?", "Python Basics"),
    ("What is the purpose of the finally block?", "Python Basics"),
    ("How can I import a module in Python?", "Python Basics"),
    ("What is a lambda function?", "Python Basics"),
    ("What are Python sets used for?", "Python Basics"),
    ("How do I remove an item from a dictionary?", "Python Basics"),
    ("What is the difference between append and extend?", "Python Basics"),
    ("How do I read a text file in Python?", "Python Basics"),
    ("What is object-oriented programming in Python?", "Python Basics"),
    ("What is the difference between a class and an object?", "Python Basics"),
    ("What does the self keyword mean in Python?", "Python Basics"),
    ("How does inheritance work in Python?", "Python Basics"),
    ("What is a list comprehension?", "Python Basics"),
    ("How can I find the length of a string?", "Python Basics"),

    # DSA — 30 questions
    ("What is the time complexity of binary search?", "DSA"),
    ("How does linear search work?", "DSA"),
    ("What is the difference between an array and a linked list?", "DSA"),
    ("How do I reverse a singly linked list?", "DSA"),
    ("What is a stack data structure?", "DSA"),
    ("How does a queue work?", "DSA"),
    ("What is the difference between a stack and a queue?", "DSA"),
    ("How can I implement a stack using arrays?", "DSA"),
    ("What is a circular queue?", "DSA"),
    ("How does a hash table store data?", "DSA"),
    ("What is a collision in hashing?", "DSA"),
    ("Explain the working of merge sort.", "DSA"),
    ("What is the average time complexity of quicksort?", "DSA"),
    ("How does bubble sort work?", "DSA"),
    ("What is the difference between BFS and DFS?", "DSA"),
    ("How do I traverse a binary tree?", "DSA"),
    ("What is a binary search tree?", "DSA"),
    ("How can I find the height of a binary tree?", "DSA"),
    ("What is a heap data structure?", "DSA"),
    ("How does a priority queue work?", "DSA"),
    ("What is dynamic programming?", "DSA"),
    ("How does the Fibonacci problem use memoization?", "DSA"),
    ("What is the greedy algorithm approach?", "DSA"),
    ("How do I detect a cycle in a linked list?", "DSA"),
    ("What is the two-pointer technique?", "DSA"),
    ("How can I find duplicates in an array efficiently?", "DSA"),
    ("What is a graph adjacency list?", "DSA"),
    ("What is the time complexity of inserting into a hash set?", "DSA"),
    ("How does recursion work in algorithm design?", "DSA"),
    ("What is the difference between Big O and Big Theta?", "DSA"),

    # Aptitude — 30 questions
    ("A number increases from 200 to 250. What is the percentage increase?", "Aptitude"),
    ("What is 25 percent of 480?", "Aptitude"),
    ("A product costs 800 rupees and has a 10 percent discount. Find the selling price.", "Aptitude"),
    ("The ratio of boys to girls is 3 to 2. If there are 30 boys, how many girls are there?", "Aptitude"),
    ("Find the average of 12, 18, 20, 25 and 30.", "Aptitude"),
    ("A train travels 180 kilometres in 3 hours. Find its speed.", "Aptitude"),
    ("How long will a car take to travel 240 kilometres at 60 kilometres per hour?", "Aptitude"),
    ("A person completes a task in 10 days. What fraction of the work is completed in one day?", "Aptitude"),
    ("Two workers complete a job in 6 days and 12 days individually. How long together?", "Aptitude"),
    ("Find the simple interest on 5000 rupees at 5 percent per annum for 2 years.", "Aptitude"),
    ("Calculate the compound interest on 1000 rupees at 10 percent annually for 2 years.", "Aptitude"),
    ("A shopkeeper buys an item for 400 rupees and sells it for 500. Find the profit percentage.", "Aptitude"),
    ("If 5 pens cost 60 rupees, what is the cost of 8 pens?", "Aptitude"),
    ("Find the next number in the series 2, 6, 12, 20, 30.", "Aptitude"),
    ("Find the odd one out: 4, 9, 16, 25, 36, 45.", "Aptitude"),
    ("A father is three times as old as his son. Their ages add up to 48. Find their ages.", "Aptitude"),
    ("If today is Monday, what day will it be after 45 days?", "Aptitude"),
    ("How many ways can 3 people be arranged in a row?", "Aptitude"),
    ("What is the probability of getting a head when a fair coin is tossed?", "Aptitude"),
    ("A bag contains 3 red and 2 blue balls. Find the probability of picking a red ball.", "Aptitude"),
    ("A can finish work in 8 days and B in 24 days. Find their combined work rate.", "Aptitude"),
    ("If 20 workers finish a task in 15 days, how many days will 30 workers take?", "Aptitude"),
    ("A number is divided in the ratio 2:3 and the total is 100. Find the two parts.", "Aptitude"),
    ("Find the missing number: 5, 10, 20, 40, __.", "Aptitude"),
    ("A person walks 5 kilometres north and 3 kilometres east. How far are they from the starting point?", "Aptitude"),
    ("If the cost price is 750 rupees and the loss is 20 percent, find the selling price.", "Aptitude"),
    ("What is the least common multiple of 12 and 18?", "Aptitude"),
    ("Find the highest common factor of 36 and 60.", "Aptitude"),
    ("A pipe fills a tank in 4 hours. What fraction of the tank does it fill in one hour?", "Aptitude"),
    ("If 40 percent of a number is 80, find the number.", "Aptitude"),
]

df = pd.DataFrame(data, columns=["question", "topic"])
validate_dataset(df)

additional_training_data = [
    # Python Basics — varied language, syntax, and built-in behavior.
    ("Explain how variables and data types are used in a Python script.", "Python Basics"),
    ("When should I choose a tuple instead of a list in Python?", "Python Basics"),
    ("How can a Python function return more than one value?", "Python Basics"),
    ("What does the __main__ check do in a Python file?", "Python Basics"),
    ("Why does indentation matter in Python?", "Python Basics"),
    ("How do I loop through keys and values in a Python dictionary?", "Python Basics"),
    ("Can I change a string after creating it in Python?", "Python Basics"),
    ("What is the difference between input and print in Python?", "Python Basics"),
    ("How can I catch a ValueError in Python?", "Python Basics"),
    ("How do default arguments work in a Python function?", "Python Basics"),
    ("What is a Python module, and how do I import it?", "Python Basics"),
    ("How do I build a list with a comprehension in Python?", "Python Basics"),
    ("What does None mean in Python?", "Python Basics"),
    ("When would I use a set instead of a list in Python?", "Python Basics"),
    ("How do *args and **kwargs work in Python functions?", "Python Basics"),
    ("What is the difference between local and global variables in Python?", "Python Basics"),
    ("How can I safely open a file with a Python context manager?", "Python Basics"),
    ("Why might a Python function use a return statement?", "Python Basics"),
    ("What does self refer to inside a Python class?", "Python Basics"),
    ("How do I convert numeric strings to integers in Python?", "Python Basics"),

    # DSA — short definitions and varied algorithm/data-structure questions.
    ("What is DSA?", "DSA"),
    ("Explain data structures.", "DSA"),
    ("What is an algorithm?", "DSA"),
    ("Explain stack and queue.", "DSA"),
    ("What is binary search?", "DSA"),
    ("Explain linked lists.", "DSA"),
    ("What is time complexity?", "DSA"),
    ("How does a hash map support key lookup?", "DSA"),
    ("How do breadth-first and depth-first graph traversals differ?", "DSA"),
    ("Why does merge sort take O(n log n) time?", "DSA"),
    ("How does a binary search tree organize its values?", "DSA"),
    ("What does a graph adjacency matrix represent?", "DSA"),
    ("How can a queue be implemented using two stacks?", "DSA"),
    ("What is the space complexity of recursive calls?", "DSA"),
    ("How can I detect a cycle in a directed graph?", "DSA"),
    ("When is a min-heap useful?", "DSA"),
    ("What makes a sorting algorithm stable?", "DSA"),
    ("How does memoization avoid repeated algorithm work?", "DSA"),
    ("What is the sliding window technique used for?", "DSA"),
    ("Compare arrays and linked lists for inserting an item.", "DSA"),

    # Aptitude — arithmetic, quantitative reasoning, and word problems.
    ("A shirt costs 1200 rupees and is discounted by 15 percent. What is the sale price?", "Aptitude"),
    ("The ratio of two quantities is 4:7 and their sum is 99. Find both quantities.", "Aptitude"),
    ("A bus covers 150 kilometres in 2.5 hours. What is its average speed?", "Aptitude"),
    ("Find the average of 14, 19, 23, and 28.", "Aptitude"),
    ("If 35 percent of a number is 70, what is the number?", "Aptitude"),
    ("A sum earns 600 rupees simple interest in 3 years at 5 percent per year. Find the principal.", "Aptitude"),
    ("A and B finish a job in 12 and 18 days. How long do they take working together?", "Aptitude"),
    ("A shop buys a bag for 900 rupees and sells it for 1080. Find the profit percentage.", "Aptitude"),
    ("A train 120 metres long passes a pole in 8 seconds. Find its speed in metres per second.", "Aptitude"),
    ("A box has 5 green and 3 yellow balls. What is the chance of selecting a yellow ball?", "Aptitude"),
    ("What is the next term in the number pattern 3, 8, 15, 24, 35?", "Aptitude"),
    ("A family's monthly income is 40,000 rupees and it saves 6,000. What percentage is saved?", "Aptitude"),
    ("If 8 notebooks cost 240 rupees, how much do 13 notebooks cost at the same rate?", "Aptitude"),
    ("A can complete a task in 15 days. What fraction of the task does A complete each day?", "Aptitude"),
    ("The ages of two people are in a 5:3 ratio and total 64 years. Find their ages.", "Aptitude"),
    ("A car travels 90 kilometres at 45 kilometres per hour. How much time does the trip take?", "Aptitude"),
    ("How many different two-letter arrangements can be made from A, B, and C without repetition?", "Aptitude"),
    ("A fair coin is tossed three times. What is the probability of getting three heads?", "Aptitude"),
    ("A number is increased by 20 percent and becomes 360. What was the original number?", "Aptitude"),
    ("A tank is 3/5 full and contains 240 litres. What is its total capacity?", "Aptitude"),
]

project_root = Path(__file__).resolve().parent.parent
dataset_directory = project_root / "dataset"
dataset_directory.mkdir(parents=True, exist_ok=True)
output_path = dataset_directory / "student_questions.csv"
df.to_csv(output_path, index=False, encoding="utf-8")

X_train, _, y_train, _ = split_dataset(df)
training_data = pd.DataFrame({"question": X_train, "topic": y_train}).reset_index(drop=True)
additions = pd.DataFrame(additional_training_data, columns=["question", "topic"])
validate_dataset(additions)
baseline_questions = {question.casefold() for question in df["question"]}
if baseline_questions.intersection(question.casefold() for question in additions["question"]):
    raise ValueError("Added training questions must not duplicate baseline questions.")
training_data = pd.concat([training_data, additions], ignore_index=True)
validate_dataset(training_data)
training_path = dataset_directory / "training_questions.csv"
training_data.to_csv(training_path, index=False, encoding="utf-8")

print("Dataset created successfully!")
print(f"Original benchmark questions: {len(df)}")
print("\nQuestions per category:")
print(df["topic"].value_counts())
print(f"\nSaved to: {output_path}")
print(f"Training-only questions: {len(training_data)}")
print("Training questions per category:")
print(training_data["topic"].value_counts())
print(f"Saved to: {training_path}")
