"""Carbon Intelligence Agent: answers questions about the platform through a fixed set of permission-scoped tools.

Design rules (each has a test):
  * No SQL from the model, ever. The model can only call registered tools with validated arguments.
  * Permissions are enforced in the tool layer from the signed-in user, never from anything the model or the question says.
  * Every tool call, denial and question is written to Agent_Audit.
  * Tool output is data, not instructions: names and text from the database are sanitised and passed back as data.
  * A grounding check flags any figure in an answer that does not appear in the tool output it was built from.
  * Read-only: the agent cannot trade, list, bid, create auctions or change anything.
"""
