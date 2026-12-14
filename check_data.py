import pandas as pd

customers = pd.read_csv("data/customers.csv")
tickets = pd.read_csv("data/tickets.csv")

print("Customer dataset shape:", customers.shape)
print("Ticket dataset shape:", tickets.shape)

print("\nCustomer dataset:")
print(customers.head())

print("\nTicket dataset:")
print(tickets.head())