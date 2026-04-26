# rte

## Description

Small library for solving plane-parallel RTE with azimuthal symmetry and polarization using the MC method.

For examples see `/examples` folder.

## Build

Libary requires having latest:
- lua (as scripting language)
- clang and cmake (for compilation)
- python (for plotting examples)


```
$ lua ./scripts/build.lua lib
```

Note: For plotting, it is recommended to use a .venv with the provided requirements.txt.
