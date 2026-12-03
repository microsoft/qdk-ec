# DEQ Language Support for VS Code

Syntax highlighting for `.deq` quantum error correction files.

## Features

- Syntax highlighting for all DEQ constructs:
  - `CODE`, `GADGET`, `COMPOSE`, `PROGRAM` blocks
  - Logical `ACTION` blocks and `READOUT AUTO`, `_`, and `FLIP`
  - Bare and multiline decorators, including nested object/array arguments,
    strings, booleans, null, and numeric values; decorators inside `CODE` blocks
  - `LOGICAL`, `STABILIZER` declarations with Pauli products
  - `INPUT`, `OUTPUT`, `CHECK`, `READOUT` statements
  - `ERROR(prob)` and `MEASURE(count)` statements
  - `LOSS_ERROR(prob)` instructions and `LOSS(...)` loss-model statements with their `SE`/`CE`/`L`/`OUT.L`/`M` targets
  - `CORRELATED_ERROR`, `ELSE_CORRELATED_ERROR`, and `E` channels with mixed physical loss (`L0`) and Pauli targets
  - Non-Clifford gates, including Pauli-product rotations and `U`/`U3`, with `rad` angle suffixes such as `R_X(0.5rad)` and `U3(-0.5rad,0.25,1e-3rad)`
  - Distinct colors for check (`C0`), Pauli (`X0`/`Y0`/`Z0`), readout (`R0`), and logical Pauli shortcut (`LX0`/`LY0`/`LZ0`) targets
  - `ASSERT_EQ` assertions
  - Decorators including `@METADATA`, `@START`, and `@DELAY`, with multiline arguments,
    nested objects/arrays, quoted property names, strings, booleans, `null`, and scientific notation
  - Keyword metadata such as `@METADATA(label="data", mytool_options={"enabled": true})`,
    with identifier keyword names and multiple consecutive annotation lines
  - Gadget applications with `IN(...)` / `OUT(...)` port bindings
  - Embedded Stim instructions with all target types
- Comment toggling (`#`)
- Bracket matching and auto-closing
- Code folding for `{ }` blocks

## Installation

### Option 1: Copy to extensions directory

```bash
cp -r vscode-deq ~/.vscode/extensions/vscode-deq-0.1.0
```

Restart VS Code, then open any `.deq` file.

### Option 2: Package as .vsix

```bash
cd vscode-deq
npx @vscode/vsce package
code --install-extension vscode-deq-0.1.0.vsix
```

### Option 3: Development mode

1. Open the `vscode-deq/` folder in VS Code
2. Press **F5** to launch an Extension Development Host
3. Open a `.deq` file in the new window

## Testing

Run the grammar tests with Node.js 18 or newer:

```bash
npm ci
npm test
```

The tests tokenize DEQ using VS Code's TextMate engine and Oniguruma, including
multiline nested metadata and recovery to ordinary DEQ highlighting afterward.
