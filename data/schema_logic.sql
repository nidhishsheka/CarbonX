-- Triggers and views. Loaded AFTER seed data so inserts don't fire triggers
CREATE TRIGGER auto_emission_record AFTER INSERT ON Activity_Data FOR EACH ROW BEGIN INSERT INTO Emission_Record (activity_id, emission_kg) SELECT NEW.activity_id, NEW.quantity * ef.factor_value FROM Emission_Factor ef WHERE ef.source_id = NEW.source_id AND ef.is_active = 1; END;
-- (the allowance-surplus -> wallet trigger was retired in Phase 12: the wallet is a projection of the serial holdings)
