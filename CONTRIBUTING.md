# Contributing Guidelines

## 🤝 How to Contribute

We welcome contributions! Please follow these guidelines:

### Before Starting
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Keep commits atomic and descriptive

### Code Standards

#### TypeScript/JavaScript
```typescript
// Use strict type checking
// Every function must have types
// Use ESLint and Prettier
```

Run formatter:
```bash
npm run format
npm run lint
```

#### Python
```python
# Follow PEP 8
# Use type hints for all functions
# Write docstrings
```

Format code:
```bash
black ai-services/
flake8 ai-services/
mypy ai-services/
```

### Testing Requirements

- Write tests for new features
- Ensure all tests pass
- Maintain 80%+ code coverage

```bash
npm run test
pytest ai-services/
```

### Commit Message Format

```
type(scope): subject

body

footer
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

Example:
```
feat(chat): add message export functionality

- Add export to PDF
- Add export to DOCX
- Add share link generation

Closes #123
```

### Pull Request Process

1. Update README.md with new features
2. Update documentation
3. Add tests for new functionality
4. Ensure CI passes
5. Request review from maintainers

### Development Setup

```bash
# 1. Clone and setup
git clone <your-fork>
cd desktop-ai-assistant
npm run install:all

# 2. Create branch
git checkout -b feature/your-feature

# 3. Make changes
# 4. Test thoroughly
npm run test

# 5. Format and lint
npm run format
npm run lint

# 6. Commit and push
git add .
git commit -m "feat: your feature"
git push origin feature/your-feature

# 7. Open PR on GitHub
```

---

## 🐛 Reporting Bugs

Use GitHub Issues with this template:

```markdown
## Description
Clear description of the bug

## Steps to Reproduce
1. Step 1
2. Step 2
3. Step 3

## Expected Behavior
What should happen

## Actual Behavior
What actually happens

## Environment
- OS: Windows/macOS/Linux
- Node version: x.x.x
- Python version: x.x.x
```

---

## 💡 Suggesting Features

Create a GitHub Discussion with:
- Feature title
- Use case
- Implementation approach (optional)
- Mockups/examples (if applicable)

---

## 📚 Documentation

- Keep README updated
- Add inline code comments
- Document new APIs
- Update relevant docs/

---

## 🎯 Code Review Checklist

- [ ] Code follows style guidelines
- [ ] Tests added/updated
- [ ] Documentation updated
- [ ] No breaking changes
- [ ] Performance impact considered
- [ ] Security implications reviewed

---

## 📝 License

By contributing, you agree your code is licensed under MIT.

---

**Thank you for contributing to Desktop AI Assistant! 🚀**
