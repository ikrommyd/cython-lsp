(decorator) @annotation

(class_definition
  "class" @context
  name: (identifier) @name) @item

(function_definition
  "async"? @context
  "def" @context
  name: (_) @name) @item

(cdef_statement
  ["cdef" "cpdef"] @context
  (cvar_def
    (maybe_typed_name
      name: (_) @name)
    (c_function_definition))) @item

(cvar_decl
  (c_name
    (identifier) @name)
  (c_function_definition)) @item

(struct
  (c_identifier
    name: (identifier) @name)) @item

(cppclass
  (c_identifier
    name: (identifier) @name)) @item

(enum
  .
  (identifier) @name) @item

(fused
  .
  (identifier) @name) @item
