//! Plan schema: an Arrow schema whose fields also remember which table they came from.

use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Schema, SchemaRef};

use crate::error::{QfError, Result};
use crate::expr::Column;

/// One output column of a plan node: an Arrow field plus an optional table qualifier.
#[derive(Debug, Clone, PartialEq)]
pub struct QfField {
    /// Table name or alias this column belongs to (`None` for computed columns).
    pub qualifier: Option<String>,
    /// Name, data type and nullability.
    pub field: Field,
}

impl QfField {
    /// Create a field.
    pub fn new(qualifier: Option<&str>, field: Field) -> Self {
        Self {
            qualifier: qualifier.map(str::to_string),
            field,
        }
    }

    /// Unqualified column name.
    pub fn name(&self) -> &str {
        self.field.name()
    }

    /// Arrow data type.
    pub fn data_type(&self) -> &DataType {
        self.field.data_type()
    }

    /// Whether the column may contain NULLs.
    pub fn is_nullable(&self) -> bool {
        self.field.is_nullable()
    }

    /// `qualifier.name` or just `name`.
    pub fn qualified_name(&self) -> String {
        self.column().to_string()
    }

    /// A column reference that resolves to exactly this field.
    pub fn column(&self) -> Column {
        Column {
            relation: self.qualifier.clone(),
            name: self.name().to_string(),
        }
    }
}

/// Ordered list of fields produced by a logical plan node.
#[derive(Debug, Clone, PartialEq)]
pub struct QfSchema {
    fields: Vec<QfField>,
}

impl QfSchema {
    /// Build a schema, rejecting two fields with the same qualifier and name.
    pub fn new(fields: Vec<QfField>) -> Result<Self> {
        for (i, a) in fields.iter().enumerate() {
            for b in &fields[..i] {
                if a.qualifier == b.qualifier && a.name() == b.name() {
                    return Err(QfError::Plan(format!(
                        "duplicate column {} in output; add an alias",
                        a.qualified_name()
                    )));
                }
            }
        }
        Ok(Self { fields })
    }

    /// Schema of a base table, every field qualified by `qualifier`.
    pub fn from_arrow(qualifier: &str, schema: &Schema) -> Result<Self> {
        let fields = schema
            .fields()
            .iter()
            .map(|f| QfField::new(Some(qualifier), f.as_ref().clone()))
            .collect();
        Self::new(fields)
    }

    /// All fields in order.
    pub fn fields(&self) -> &[QfField] {
        &self.fields
    }

    /// Field at position `i`.
    pub fn field(&self, i: usize) -> &QfField {
        &self.fields[i]
    }

    /// Number of fields.
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// True if there are no fields.
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Left fields followed by right fields (the schema of a join).
    pub fn join(&self, right: &QfSchema) -> Result<Self> {
        let mut fields = self.fields.clone();
        fields.extend(right.fields.iter().cloned());
        Self::new(fields)
    }

    /// Same fields, all re-qualified with `alias` (for `(subquery) AS alias`).
    pub fn with_qualifier(&self, alias: &str) -> Result<Self> {
        let fields = self
            .fields
            .iter()
            .map(|f| QfField::new(Some(alias), f.field.clone()))
            .collect();
        Self::new(fields)
    }

    /// Same fields, all marked nullable (the padded side of an outer join).
    pub fn into_nullable(self) -> Self {
        let fields = self
            .fields
            .into_iter()
            .map(|f| QfField {
                field: f.field.with_nullable(true),
                qualifier: f.qualifier,
            })
            .collect();
        Self { fields }
    }

    /// Resolve a column reference to a field index.
    /// Unqualified names must match exactly one field, otherwise they are ambiguous.
    pub fn index_of_column(&self, col: &Column) -> Result<usize> {
        let matches: Vec<usize> = self
            .fields
            .iter()
            .enumerate()
            .filter(|(_, f)| {
                f.name() == col.name
                    && match &col.relation {
                        Some(r) => f.qualifier.as_deref() == Some(r.as_str()),
                        None => true,
                    }
            })
            .map(|(i, _)| i)
            .collect();
        match matches.as_slice() {
            [i] => Ok(*i),
            [] => Err(QfError::Plan(format!(
                "column {col} not found; available: [{}]",
                self.qualified_names().join(", ")
            ))),
            _ => Err(QfError::Plan(format!(
                "column reference {col} is ambiguous"
            ))),
        }
    }

    /// The field a column reference resolves to.
    pub fn field_for_column(&self, col: &Column) -> Result<&QfField> {
        Ok(self.field(self.index_of_column(col)?))
    }

    /// Qualified names of all fields, for error messages.
    pub fn qualified_names(&self) -> Vec<String> {
        self.fields.iter().map(QfField::qualified_name).collect()
    }

    /// Plain Arrow schema (qualifiers dropped).
    pub fn to_arrow(&self) -> SchemaRef {
        let fields: Vec<Field> = self.fields.iter().map(|f| f.field.clone()).collect();
        Arc::new(Schema::new(fields))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_tables() -> QfSchema {
        let t = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("a", DataType::Int64, false),
        ]);
        let u = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("b", DataType::Utf8, true),
        ]);
        let left = QfSchema::from_arrow("t", &t).unwrap();
        let right = QfSchema::from_arrow("u", &u).unwrap();
        left.join(&right).unwrap()
    }

    #[test]
    fn resolves_unique_unqualified_name() {
        let s = two_tables();
        assert_eq!(s.index_of_column(&Column::from_name("b")).unwrap(), 3);
    }

    #[test]
    fn resolves_qualified_name() {
        let s = two_tables();
        let col = Column::new(Some("u"), "id");
        assert_eq!(s.index_of_column(&col).unwrap(), 2);
    }

    #[test]
    fn rejects_ambiguous_name() {
        let s = two_tables();
        let err = s.index_of_column(&Column::from_name("id")).unwrap_err();
        assert!(err.to_string().contains("ambiguous"));
    }

    #[test]
    fn rejects_unknown_name() {
        let s = two_tables();
        let err = s.index_of_column(&Column::from_name("zzz")).unwrap_err();
        assert!(err.to_string().contains("not found"));
    }

    #[test]
    fn self_join_needs_aliases() {
        let t = Schema::new(vec![Field::new("id", DataType::Int64, false)]);
        let s = QfSchema::from_arrow("t", &t).unwrap();
        assert!(s.join(&s).is_err());
    }
}
