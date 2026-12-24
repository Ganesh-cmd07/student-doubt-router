
import pandas as pd
from pathlib import Path

if __package__:
    from .train import validate_dataset
else:
    from train import validate_dataset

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

output_path = Path(__file__).resolve().parent.parent / "dataset" / "student_questions.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False, encoding="utf-8")

print("Dataset created successfully!")
print(f"Total questions: {len(df)}")
print("\nQuestions per category:")
print(df["topic"].value_counts())
print(f"\nSaved to: {output_path}")
