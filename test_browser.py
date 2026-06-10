from tools.browser_tool import browser_search_duckduckgo, browser_extract_page

print("Testing browser search...")
result = browser_search_duckduckgo("Mixture of Experts LLM efficiency")
print(result)

print("\nTesting page extraction...")
page = browser_extract_page("https://huggingface.co/blog/moe")
print(page["title"])
print(page["headings"][:5])
print(page["error"])