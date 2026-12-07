import cyber as cy
def handle_response(message) -> str:
    ans = cy.custom_input_prediction(message)
    print(ans,"its in response file")
    return ans